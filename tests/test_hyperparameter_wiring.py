"""Regression tests for hyperparameter wiring between config, CLI and consumers."""

from __future__ import annotations

import random
import sys

import numpy as np
import torch
import yaml

from deitnetra.config import Config
from deitnetra.train.loss import cross_entropy_loss


def test_seed_everything_is_reproducible():
    from deitnetra.cli.train import _seed_everything

    _seed_everything(123)
    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    _seed_everything(123)
    second = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert first == second


def test_base_yaml_values_survive_without_cli_overrides(monkeypatch):
    from deitnetra.cli.train import _apply_cli_overrides, parse_args

    monkeypatch.setattr(sys, "argv", [
        "prog", "--train-manifest", "x", "--dev-manifest", "y",
    ])
    with open("configs/base.yaml", "r", encoding="utf-8") as handle:
        config = _apply_cli_overrides(Config.from_dict(yaml.safe_load(handle)), parse_args())

    assert config.train.max_batch_images == 64
    assert config.train.batch_tokens == 8192
    assert config.train.base_lr == 5e-4
    assert config.model.enc_d_model == 0
    assert config.model.layer_scale_init == 0.01
    assert config.train.decoder_lr_scale == 0.1
    assert config.train.xattn_lr_scale == 0.1
    assert config.train.kd_weight == 0.0
    assert config.train.teacher_dir == ""
    assert config.train.log_every == 100


def test_teacher_logits_lookup_reads_shards(tmp_path):
    import json

    from deitnetra.distill.teacher import TeacherLogits

    kd_dir = tmp_path / "kd"
    kd_dir.mkdir()
    idx = np.arange(10, dtype=np.int16).reshape(5, 2)
    prob = np.full((5, 2), 0.5, dtype=np.float16)
    offsets = np.array([0, 3, 5], dtype=np.int64)
    idx.tofile(kd_dir / "shard0000.idx.i16")
    prob.tofile(kd_dir / "shard0000.prob.f16")
    offsets.tofile(kd_dir / "shard0000.offsets.i64")
    (kd_dir / "meta.json").write_text(json.dumps({
        "topk": 2,
        "rows": 2,
        "shards": [
            {"prefix": "shard0000", "row_start": 0, "row_end": 2, "positions": 5}
        ],
    }), encoding="utf-8")

    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("image\ttext\na.png\tx\nb.png\ty\n", encoding="utf-8")

    teacher = TeacherLogits(kd_dir, manifest)
    teacher_idx, teacher_prob, valid = teacher.lookup(["a.png", "b.png"], 4, "cpu")

    assert teacher_idx.shape == (2, 4, 2)
    assert teacher_prob.shape == (2, 4, 2)
    assert bool(valid[0, :3].all()) and not bool(valid[0, 3])
    assert bool(valid[1, :2].all()) and not bool(valid[1, 2])
    assert teacher.lookup(["missing.png"], 4, "cpu") is None


def test_manifests_are_optional_and_fall_back_to_config(monkeypatch):
    from deitnetra.cli.train import parse_args

    monkeypatch.setattr(sys, "argv", ["prog"])
    assert parse_args().train_manifest is None


def test_eos_weighting_uses_configured_eos_id():
    logits = torch.zeros(1, 2, 10)
    targets = torch.tensor([[4, 5]])

    without = cross_entropy_loss(logits, targets, eos_weight=10.0, eos_id=3)
    with_eos = cross_entropy_loss(logits, targets, eos_weight=10.0, eos_id=4)

    assert with_eos > without


def test_evaluate_forwards_max_factor_and_nhead(monkeypatch, tmp_path):
    import deitnetra.cli.evaluate as ev

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "model": {"nhead": 4, "max_factor": 16, "vocab_size": 50, "d_model": 32},
            "train": {},
        }),
        encoding="utf-8",
    )

    captured = {}

    class DummyModel:
        def to(self, device):
            return self

    def fake_loader(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(ev, "read_manifest", lambda path: [])
    monkeypatch.setattr(ev, "SimpleTokenizer", lambda path: object())
    monkeypatch.setattr(ev, "DeiTNetraOCR", lambda config: DummyModel())
    monkeypatch.setattr(ev, "load_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(ev, "build_dataloader", fake_loader)
    monkeypatch.setattr(ev, "evaluate_teacher_forced", lambda *a, **k: 0.0)
    monkeypatch.setattr(ev, "evaluate_greedy", lambda *a, **k: 0.0)
    monkeypatch.setattr(sys, "argv", [
        "prog", "--checkpoint", "ck.pth", "--manifest", "m.tsv",
        "--config", str(config_path),
    ])

    assert ev.main() == 0
    assert captured["max_factor"] == 16
    assert captured["nhead"] == 4
