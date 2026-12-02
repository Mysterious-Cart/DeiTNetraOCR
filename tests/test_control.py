"""Tests for live training controls and the loop integration."""

from __future__ import annotations

import json
import threading
import types

import pytest
import torch
from torch import nn

import deitnetra.train.loop as loop_mod
from deitnetra.config import Config, DataConfig, ModelConfig, TokenizerConfig, TrainConfig
from deitnetra.model.model import DeiTNetraOCR
from deitnetra.train.control import (
    ControlState,
    TrainingStopped,
    apply_freeze,
    apply_start_overrides,
    parameter_groups,
)
from deitnetra.train.loop import train_one_epoch


# --------------------------------------------------------------------- helpers


def _model_config(**kw):
    base = dict(vocab_size=50, d_model=32, nhead=4, num_encoder_layers=2,
                num_decoder_layers=2, dim_feedforward=64, layer_scale_init=0.0)
    base.update(kw)
    return ModelConfig(**base)


def _config(model_config):
    return Config(model=model_config, train=TrainConfig(),
                  data=DataConfig(), tokenizer=TokenizerConfig())


def _model(**kw):
    return DeiTNetraOCR(_model_config(**kw))


class FakeModel(nn.Module):
    """Minimal model: one Parameter, forward returns a scalar."""

    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.randn(2, 2))
        self.config = types.SimpleNamespace(pad_id=0)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.p.sum()


class FakeOptimizer:
    def __init__(self) -> None:
        self.param_groups: list[dict] = []

    def zero_grad(self) -> None:
        pass

    def step(self) -> None:
        pass


class MultiLoader:
    def __init__(self, batches: list[dict]) -> None:
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)


class FakeLogger:
    def __init__(self) -> None:
        self.logs: list[str] = []
        self.events: list[tuple[str, dict]] = []

    def log(self, message: str) -> None:
        self.logs.append(message)

    def event(self, name: str, **data) -> None:
        self.events.append((name, data))


def _batch() -> dict:
    return {
        "images": [torch.randn(1, 4, 8)],
        "labels": torch.tensor([[2, 4, 3]]),
        "label_lengths": torch.tensor([3]),
        "paths": ["p"],
    }


@pytest.fixture()
def loss_stub(monkeypatch):
    loss = torch.tensor(1.0, requires_grad=True)
    monkeypatch.setattr(loop_mod, "combined_loss", lambda *a, **k: (loss, loss, 1))


# ------------------------------------------------------------------ ControlState


def test_defaults_and_snapshot(tmp_path):
    lr = {"pixel": 1e-4, "decoder": 2e-5, "xattn": 3e-6}
    control = ControlState(tmp_path, lr=lr)
    snapshot = control.snapshot()

    assert snapshot["seq"] == 0
    assert snapshot["paused"] is False
    assert snapshot["stop"] is None
    assert snapshot["staged"] == {"lr": lr, "freeze": []}
    assert snapshot["pending_restart"] is None
    assert not (tmp_path / "control.json").exists()  # reads never create the file


def test_write_is_atomic_and_seq_increments(tmp_path):
    control = ControlState(tmp_path)
    control.set_paused(True)

    path = tmp_path / "control.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["paused"] is True
    assert data["seq"] == 1
    assert not list(tmp_path.glob("*.tmp"))

    control.set_paused(False)
    assert json.loads(path.read_text(encoding="utf-8"))["seq"] == 2


def test_corrupt_state_falls_back_to_defaults(tmp_path):
    path = tmp_path / "control.json"
    path.write_text("{not valid json", encoding="utf-8")
    control = ControlState(tmp_path, lr={"pixel": 1e-4})

    snapshot = control.snapshot()
    assert snapshot["paused"] is False
    assert snapshot["stop"] is None
    assert snapshot["staged"]["lr"]["pixel"] == 1e-4

    control.set_paused(True)  # recovers by overwriting the corrupt file
    assert json.loads(path.read_text(encoding="utf-8"))["paused"] is True


def test_partial_state_is_merged_with_defaults(tmp_path):
    (tmp_path / "control.json").write_text(
        json.dumps({"paused": True, "staged": {"lr": {"decoder": 7e-5}}}),
        encoding="utf-8",
    )
    snapshot = ControlState(tmp_path).snapshot()
    assert snapshot["paused"] is True
    assert snapshot["staged"]["lr"]["pixel"] == 5e-4
    assert snapshot["staged"]["lr"]["decoder"] == 7e-5


def test_set_staged_and_pending_restart_is_one_shot(tmp_path):
    control = ControlState(tmp_path)
    control.set_staged(lr={"pixel": 1e-3}, freeze=["encoder.layers.0"])

    staged = control.snapshot()["staged"]
    assert staged["lr"]["pixel"] == 1e-3
    assert staged["lr"]["decoder"] == 5e-5
    assert staged["freeze"] == ["encoder.layers.0"]

    pending = control.stage_for_restart()
    assert pending["lr"]["pixel"] == 1e-3
    assert pending["freeze"] == ["encoder.layers.0"]
    assert control.snapshot()["pending_restart"] == pending

    assert control.consume_pending_restart() == pending
    assert control.consume_pending_restart() is None
    assert control.snapshot()["pending_restart"] is None


def test_pause_and_stop_polling(tmp_path):
    control = ControlState(tmp_path)
    control.set_paused(True)
    assert control.poll() == {"paused": True, "stop": None}

    control.request_stop(True)
    assert control.poll() == {"paused": True, "stop": "restart"}
    assert control.wait_if_paused()["stop"] == "restart"

    control.set_paused(False)
    control.request_stop(False)
    assert control.poll()["stop"] == "stop"


def test_wait_if_paused_blocks_until_resumed(tmp_path):
    control = ControlState(tmp_path)
    control.set_paused(True)

    timer = threading.Timer(0.2, control.set_paused, args=(False,))
    timer.daemon = True
    timer.start()
    state = control.wait_if_paused(poll_seconds=0.02)
    timer.join(timeout=2.0)

    assert state["paused"] is False
    assert control.poll()["paused"] is False


# ------------------------------------------------------------------ group rules


def test_parameter_groups_ids():
    model = _model()
    groups = parameter_groups(model)

    assert groups["encoder.layers.0"] > 0
    assert groups["encoder.layers.1"] > 0
    assert groups["decoder.layers.0"] > 0
    assert groups["decoder.layers.1"] > 0
    assert groups["decoder.layers.0.cross_attn"] > 0
    assert groups["decoder.layers.1.cross_attn"] > 0
    assert "encoder.other" in groups
    assert "decoder.other" in groups
    assert "other" in groups
    assert sum(groups.values()) == sum(p.numel() for p in model.parameters())


def test_apply_freeze_only_targets_group():
    model = _model()
    frozen = apply_freeze(model, ["decoder.layers.1.cross_attn"])
    assert frozen > 0

    for name, param in model.named_parameters():
        expected = "decoder.decoder.layers.1.multihead_attn" not in name
        assert bool(param.requires_grad) is expected, name
    assert parameter_groups(model) == parameter_groups(_model())  # counts unchanged


def test_apply_freeze_everything_raises():
    model = _model()
    with pytest.raises(ValueError) as excinfo:
        apply_freeze(model, list(parameter_groups(model)))
    message = str(excinfo.value).lower()
    assert "gradient" in message
    assert "trainable" in message
    # The failed request must not leave the model fully frozen.
    assert any(param.requires_grad for param in model.parameters())


def test_apply_start_overrides_returns_effective_lr_and_freezes():
    model = _model()
    config = _config(_model_config())
    overrides = {"lr": {"decoder": 1e-3}, "freeze": ["encoder.layers.0"]}

    effective = apply_start_overrides(model, overrides, config)

    assert effective["pixel"] == pytest.approx(config.train.base_lr)
    assert effective["decoder"] == pytest.approx(1e-3)
    assert effective["xattn"] == pytest.approx(
        config.train.base_lr * config.train.decoder_lr_scale * config.train.xattn_lr_scale
    )
    # The config object is untouched; the caller applies the LRs.
    assert config.train.base_lr == 5e-4
    assert config.train.decoder_lr_scale == 0.1
    frozen = [
        name for name, param in model.named_parameters()
        if not param.requires_grad
    ]
    assert frozen
    assert all("encoder.layers.layers.0" in name for name in frozen)


# ---------------------------------------------------------------- loop integration


class StopControl:
    def __init__(self, stop: str = "stop", after: int = 2) -> None:
        self.stop = stop
        self.after = after
        self.polls = 0
        self.waited = 0

    def poll(self):
        self.polls += 1
        return {
            "paused": False,
            "stop": self.stop if self.polls >= self.after else None,
        }

    def wait_if_paused(self, log=None):
        self.waited += 1
        return {"paused": True, "stop": None}


class PauseOnceControl:
    def __init__(self) -> None:
        self.polls = 0
        self.waited = 0

    def poll(self):
        self.polls += 1
        return {"paused": self.polls == 1, "stop": None}

    def wait_if_paused(self, log=None):
        self.waited += 1
        return {"paused": False, "stop": None}


@pytest.mark.parametrize("stop,restart", [("stop", False), ("restart", True)])
def test_train_one_epoch_stops_between_steps(loss_stub, stop, restart):
    logger = FakeLogger()
    control = StopControl(stop=stop, after=2)
    batches = [_batch() for _ in range(3)]

    with pytest.raises(TrainingStopped) as excinfo:
        train_one_epoch(
            FakeModel(),
            MultiLoader(batches),
            FakeOptimizer(),
            torch.device("cpu"),
            log_every=0,
            logger=logger,
            epoch=0,
            control=control,
        )

    assert excinfo.value.restart is restart
    assert control.polls == 2
    step_events = [data for name, data in logger.events if name == "step"]
    assert len(step_events) == 1  # the second iteration stopped before working


def test_train_one_epoch_pauses_once_then_resumes(loss_stub):
    logger = FakeLogger()
    control = PauseOnceControl()
    batches = [_batch() for _ in range(2)]

    train_one_epoch(
        FakeModel(),
        MultiLoader(batches),
        FakeOptimizer(),
        torch.device("cpu"),
        log_every=0,
        logger=logger,
        epoch=3,
        control=control,
    )

    assert control.waited == 1
    actions = [
        (data.get("action"), data.get("epoch"))
        for name, data in logger.events
        if name == "control"
    ]
    assert actions == [("paused", 3), ("resumed", 3)]
    assert len([data for name, data in logger.events if name == "step"]) == 2


def test_train_one_epoch_without_control_still_works(loss_stub):
    batches = [_batch()]
    train_one_epoch(
        FakeModel(),
        MultiLoader(batches),
        FakeOptimizer(),
        torch.device("cpu"),
        log_every=0,
    )

def test_fresh_start_is_consumed_once(tmp_path):
    control = ControlState(tmp_path, lr={"pixel": 1e-3, "decoder": 1e-4, "xattn": 1e-5})
    assert control.consume_fresh_start() is False
    control.mark_fresh_start()
    assert control.read()["fresh_start"] is True
    assert control.consume_fresh_start() is True
    assert control.consume_fresh_start() is False
    assert control.read()["fresh_start"] is False


def test_wipe_run_dir_keeps_control_json(tmp_path):
    from deitnetra.train.control import wipe_run_dir

    (tmp_path / "control.json").write_text("{}", encoding="utf-8")
    (tmp_path / "last.pth").write_text("x", encoding="utf-8")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "events.jsonl").write_text("event\n", encoding="utf-8")
    attention = tmp_path / "attention" / "epoch_1"
    attention.mkdir(parents=True)
    (attention / "sample.png").write_text("png", encoding="utf-8")

    removed = wipe_run_dir(tmp_path)

    assert sorted(removed) == ["attention", "last.pth", "logs"]
    assert (tmp_path / "control.json").exists()
    assert not (tmp_path / "last.pth").exists()
    assert not logs.exists()
    assert not (tmp_path / "attention").exists()


def test_restart_argv_strips_resume(monkeypatch):
    from deitnetra.cli.train import _restart_argv

    monkeypatch.setattr(
        "sys.argv",
        ["train.py", "--config", "c.yaml", "--resume", "auto", "--epochs", "20"],
    )
    argv = _restart_argv()
    assert "--resume" not in argv
    assert "auto" not in argv
    assert argv[-2:] == ["--epochs", "20"]

    monkeypatch.setattr(
        "sys.argv",
        ["train.py", "--config", "c.yaml", "--resume=last.pth", "--epochs", "20"],
    )
    assert "--resume=last.pth" not in _restart_argv()


def test_clear_stop_resets_pending_stop(tmp_path):
    control = ControlState(tmp_path, lr={"pixel": 1e-3, "decoder": 1e-4, "xattn": 1e-5})
    control.request_stop(False)
    assert control.read()["stop"] == "stop"
    control.clear_stop()
    assert control.read()["stop"] is None


def test_spawn_standalone_dashboard_launches_module(tmp_path, monkeypatch):
    import deitnetra.cli.train as train_mod

    captured = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs

    monkeypatch.setattr(train_mod.subprocess, "Popen", FakePopen)
    assert train_mod._spawn_standalone_dashboard(tmp_path, 8765) is True

    cmd = captured["cmd"]
    assert any("deitnetra.cli.dashboard" in str(part) for part in cmd)
    assert "--run-dir" in cmd
    assert str(tmp_path) in cmd
    assert cmd[cmd.index("--port") + 1] == "8765"
