"""Tests for diagnostics: encoder stats, cross-attention artifacts, failure isolation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from deitnetra.config import ModelConfig
from deitnetra.diagnostics.attention import (
    _attention_probs,
    _tokens_to_grid,
    capture_attention,
)
from deitnetra.diagnostics.encoder import encoder_stats
from deitnetra.model.model import DeiTNetraOCR

IMAGE_H = 16
IMAGE_W = 64


def _make_model(**overrides) -> DeiTNetraOCR:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=50,
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        layer_scale_init=0.0,
        **overrides,
    )
    model = DeiTNetraOCR(config)
    model.eval()
    return model


def _make_image() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(1, IMAGE_H, IMAGE_W)


def test_encoder_stats_keys_and_layer_lengths():
    model = _make_model()
    stats = encoder_stats(model, _make_image())

    assert "error" not in stats, stats
    assert set(stats) >= {
        "encoder_layer_norms",
        "encoder_layer_cos",
        "patch_norm",
        "patch_cos",
        "memory_tokens",
    }
    n_layers = len(model.encoder.layers.layers)
    assert n_layers == 1
    assert len(stats["encoder_layer_norms"]) == n_layers
    assert len(stats["encoder_layer_cos"]) == n_layers
    assert all(isinstance(v, float) for v in stats["encoder_layer_norms"])
    assert all(isinstance(v, float) for v in stats["encoder_layer_cos"])
    assert isinstance(stats["patch_norm"], float)
    assert isinstance(stats["patch_cos"], float)
    # image (16, 64) at patch size 8 -> 2 x 8 = 16 memory tokens
    assert stats["memory_tokens"] == 16
    assert stats["patch_norm"] > 0.0
    assert -1.0 <= stats["patch_cos"] <= 1.0


def test_encoder_stats_preserves_training_mode():
    model = _make_model()
    model.train()
    stats = encoder_stats(model, _make_image())
    assert "error" not in stats, stats
    assert model.training is True


def test_encoder_stats_removes_hooks():
    model = _make_model()
    before = sum(len(m._forward_hooks) for m in model.modules())
    encoder_stats(model, _make_image())
    after = sum(len(m._forward_hooks) for m in model.modules())
    assert after == before


def test_attention_probs_rows_sum_to_one():
    model = _make_model()
    module = model.decoder.decoder.layers[0].multihead_attn
    query = torch.randn(3, 1, 32)
    key = torch.randn(5, 1, 32)

    probs = _attention_probs(module, query, key)

    assert probs.shape == (1, 4, 3, 5)
    assert torch.all(probs >= 0)
    row_sums = probs.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_attention_probs_respects_key_padding_mask():
    model = _make_model()
    module = model.decoder.decoder.layers[0].multihead_attn
    query = torch.randn(2, 1, 32)
    key = torch.randn(4, 1, 32)
    mask = torch.tensor([[False, False, True, True]])

    probs = _attention_probs(module, query, key, mask)

    assert torch.all(probs[..., 2:] == 0)
    row_sums = probs.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_tokens_to_grid_maps_and_pads():
    grid = _tokens_to_grid(np.arange(16, dtype=np.float32), 2)
    assert grid.shape == (2, 8)
    assert float(grid[0, 0]) == 0.0
    assert float(grid[1, 7]) == 15.0

    # truncated token count: 5 tokens on a 2-row grid -> (2, 3), last slot zero
    small = _tokens_to_grid(np.ones(5, dtype=np.float32), 2)
    assert small.shape == (2, 3)
    assert small.sum() == 5.0
    assert float(small[1, 2]) == 0.0


def test_tokens_to_grid_preserves_width_on_truncation():
    grid = _tokens_to_grid(np.arange(2048, dtype=np.float32), 32, 128)
    assert grid.shape == (16, 128)
    assert float(grid[0, 127]) == 127.0
    assert float(grid[15, 127]) == 2047.0


def test_capture_attention_with_qk_norm(tmp_path):
    from pathlib import Path

    model = _make_model(qk_norm=True)
    result = capture_attention(
        model, _make_image(), None, tmp_path, 1, 0, max_steps=2
    )
    assert "error" not in result, result.get("error")
    assert Path(result["overlay"]).exists()


def test_capture_attention_writes_artifacts(tmp_path):
    model = _make_model()
    image = _make_image()

    result = capture_attention(model, image, None, tmp_path, epoch=1, sample_idx=0)

    assert "error" not in result, result
    for key in ("heatmap", "overlay", "matrix"):
        assert key in result
        assert (tmp_path / "attention" / "epoch_0001").exists()
        assert __import__("pathlib").Path(result[key]).is_file()

    with Image.open(result["heatmap"]) as heat:
        assert heat.size == (IMAGE_W, IMAGE_H)
        assert heat.mode == "RGB"
    with Image.open(result["overlay"]) as overlay:
        assert overlay.size == (IMAGE_W, IMAGE_H)
        assert overlay.mode == "RGB"

    h, w = result["grid"]
    matrix = np.load(result["matrix"])
    assert matrix.shape in {(h * w,), (h, w)}
    assert result["steps"] >= 1
    assert h == 2 and w == 8


def test_capture_attention_saved_matrix_is_a_distribution(tmp_path):
    model = _make_model()
    result = capture_attention(model, _make_image(), None, tmp_path, epoch=2, sample_idx=1)
    assert "error" not in result, result

    matrix = np.load(result["matrix"]).astype(np.float64).reshape(-1)
    filled = matrix[matrix != 0.0] if np.any(matrix != 0.0) else matrix
    assert filled.size > 0
    # Rows are normalized attention weights, so every stored value is in [0, 1]
    # and the vector is non-degenerate (not uniform).
    assert np.all(matrix >= 0.0)
    assert np.all(matrix <= 1.0 + 1e-6)
    assert matrix.std() > 0.0


def test_capture_attention_is_repeatable_and_does_not_poison_mode(tmp_path):
    model = _make_model()
    image = _make_image()

    first = capture_attention(model, image, None, tmp_path, epoch=1, sample_idx=0)
    second = capture_attention(model, image, None, tmp_path, epoch=1, sample_idx=1)

    assert "error" not in first and "error" not in second
    assert first["steps"] == second["steps"]
    assert model.training is False


@pytest.mark.parametrize("max_steps", [1, 3])
def test_capture_attention_respects_max_steps(tmp_path, max_steps):
    model = _make_model()
    result = capture_attention(
        model, _make_image(), None, tmp_path, epoch=1, sample_idx=0, max_steps=max_steps
    )
    assert "error" not in result, result
    assert 1 <= result["steps"] <= max_steps


def test_capture_attention_returns_error_without_raising(tmp_path):
    broken_model = object()
    result = capture_attention(broken_model, _make_image(), None, tmp_path, 1, 0)
    assert "error" in result
    assert not (tmp_path / "attention").exists()


def test_encoder_stats_returns_error_without_raising():
    result = encoder_stats(object(), _make_image())
    assert "error" in result


def test_encoder_stats_returns_error_on_bad_image():
    model = _make_model()
    result = encoder_stats(model, torch.randn(1, 3, 16, 64))
    assert "error" in result
