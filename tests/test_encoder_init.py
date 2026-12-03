"""Encoder block initialisation and LayerScale reporting."""

from __future__ import annotations

import torch
import pytest

from deitnetra.model.encoder import NativeResEncoder
from deitnetra.model.layerscale import LayerScale, gamma_summary, wrap_residual_layers


def _blocks(encoder: NativeResEncoder):
    return [layer.layer if isinstance(layer, LayerScale) else layer
            for layer in encoder.layers.layers]


def test_encoder_blocks_are_initialised_independently() -> None:
    torch.manual_seed(0)
    encoder = NativeResEncoder(d_model=64, nhead=4, num_layers=4, dim_feedforward=128)
    blocks = _blocks(encoder)

    for index, block in enumerate(blocks[1:], start=1):
        assert not torch.equal(blocks[0].self_attn.in_proj_weight,
                              block.self_attn.in_proj_weight), (
            f"block {index} starts identical to block 0"
        )


def test_encoder_blocks_differ_in_every_projection() -> None:
    torch.manual_seed(1)
    blocks = _blocks(NativeResEncoder(d_model=32, nhead=4, num_layers=3,
                                      dim_feedforward=64))
    first, second = blocks[0], blocks[1]
    assert not torch.equal(first.linear1.weight, second.linear1.weight)
    assert not torch.equal(first.linear2.weight, second.linear2.weight)
    assert not torch.equal(first.self_attn.out_proj.weight,
                           second.self_attn.out_proj.weight)


def test_gamma_summary_separates_frozen_encoder_from_trained_decoder() -> None:
    torch.manual_seed(0)
    encoder = NativeResEncoder(d_model=16, nhead=2, num_layers=2, dim_feedforward=32)
    wrap_residual_layers(encoder.layers.layers, 16, 0.01)

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.decoder = torch.nn.Sequential(
                LayerScale(torch.nn.Identity(), 16, 0.01),
                LayerScale(torch.nn.Identity(), 16, 0.01),
            )

    model = _Model()
    # Simulate a decoder that has trained while the encoder stayed frozen.
    with torch.no_grad():
        for layer in model.decoder:
            layer.gamma.fill_(0.4)

    summary = gamma_summary(model)
    assert summary["gamma_encoder_mean"] == pytest.approx(0.01, rel=1e-6)
    assert summary["gamma_decoder_mean"] == pytest.approx(0.4, rel=1e-6)
    assert summary["n_layerscaled"] == 4.0
