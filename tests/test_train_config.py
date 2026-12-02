"""Tests for training-loop and CLI training config wiring."""

from __future__ import annotations

import inspect
import sys
import types

import torch
from torch import nn

import deitnetra.cli.train as cli_train
import deitnetra.train.loop as loop_mod
from deitnetra.train.loop import train_one_epoch, train_one_step


class FakeModel(nn.Module):
    """Minimal model: one Parameter, forward returns p.sum()-based tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.randn(2, 2))
        self.config = types.SimpleNamespace(pad_id=0)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.p.sum()


class FakeOptimizer:
    """No-op optimizer exposing param_groups."""

    def __init__(self) -> None:
        self.param_groups: list[dict] = []

    def zero_grad(self) -> None:
        pass

    def step(self) -> None:
        pass


class FakeLoader:
    """Yields exactly one fake batch."""

    def __init__(self, batch: dict) -> None:
        self.batch = batch

    def __iter__(self):
        yield self.batch


def test_cli_optional_overrides_default_to_none(monkeypatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["prog", "--train-manifest", "x", "--dev-manifest", "y"]
    )
    args = cli_train.parse_args()
    for name in ("batch_tokens", "max_images", "enc_d_model", "lr",
                 "layer_scale_init", "max_tokens_per_line",
                 "decoder_lr_scale", "xattn_lr_scale"):
        assert getattr(args, name) is None, name
    assert args.init_encoder is None


def test_train_one_epoch_passes_grad_clip(monkeypatch) -> None:
    recorded: dict[str, float] = {}

    def fake_clip(params, value):
        recorded["clip"] = value
        return 0.0

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", fake_clip)

    loss = torch.tensor(1.0, requires_grad=True)
    monkeypatch.setattr(
        loop_mod, "combined_loss", lambda *a, **k: (loss, loss, 1)
    )

    model = FakeModel()
    optimizer = FakeOptimizer()
    batch = {
        "images": [torch.randn(1, 4, 8)],
        "labels": torch.tensor([[2, 4, 3]]),
        "label_lengths": torch.tensor([3]),
        "paths": ["p"],
    }
    loader = FakeLoader(batch)

    train_one_epoch(
        model,
        loader,
        optimizer,
        torch.device("cpu"),
        grad_clip_norm=0.25,
        max_steps=1,
    )

    assert "clip" in recorded
    assert recorded["clip"] == 0.25


def test_train_one_step_default_clip() -> None:
    sig = inspect.signature(train_one_step)
    assert sig.parameters["grad_clip_norm"].default == 1.0
