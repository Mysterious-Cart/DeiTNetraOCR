"""LayerScale: damp each residual branch by a per-channel learnable gain.

Why this exists
---------------
Measured on this model (see .hermes/research/2026-12-01_encoder-collapse-root-cause.md):

    stage            pairwise cosine between patches    vector norm
    input                        0.6336                      3.94
    encoder layer 0              0.9977                     87.88
    encoder layer 5              0.9999                    566.77

Every image patch is mapped to the same vector by the end of layer 0, and the
residual stream grows 144x while doing it. Once all positions are identical the
decoder's cross-attention *must* be uniform (all keys are the same vector), so it
can only ever see the average of the memory and can never localise a character.

A full-magnitude residual means whatever the attention block computes is added at
strength 1.0, so a saturated attention pattern (which averages everything) wipes
out the input signal in a single layer. LayerScale multiplies that branch by a
small learnable per-channel gain, so the network starts near the identity and
must *learn* to trust each sub-layer. DeiT/CaiT use exactly this to keep deep
residual stacks from collapsing.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LayerScale(nn.Module):
    """Wrap a residual sub-layer: ``out = x + gamma * (layer(x) - x)``.

    The wrapper is behaviour-preserving when ``gamma == 1``, which makes it safe
    to bolt onto an existing architecture: a checkpoint trained without LayerScale
    still produces identical outputs if you initialise ``gamma`` to ones.

    Args:
        layer: the block to wrap (a transformer encoder or decoder layer).
        width: channel count of the residual stream (d_model).
        init: initial gain. Small (1e-2) keeps early training close to identity;
            too small (<1e-4) starves the block of gradient.
    """

    def __init__(self, layer: nn.Module, width: int, init: float = 1e-2) -> None:
        super().__init__()
        self.layer = layer
        self.gamma = nn.Parameter(torch.full((width,), float(init)))

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # `x` is the residual stream (encoder src, or decoder tgt). The wrapped
        # layer returns x + delta; recovering delta this way means we do not need
        # to know which sub-layers the block contains.
        out = self.layer(x, *args, **kwargs)
        return x + self.gamma * (out - x)

    def __getattr__(self, name: str):
        """Fall through to the wrapped layer for attribute lookups.

        nn.TransformerEncoder reads ``first_layer.self_attn.batch_first`` and
        ``norm_first`` directly off the child module; without this delegation the
        wrapper makes those raise AttributeError.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            layer = self._modules.get("layer")
            if layer is not None:
                return getattr(layer, name)
            raise


def wrap_residual_layers(layers, width: int, init: float):
    """Replace each module in an in-place list/ModuleList with a LayerScale."""
    for i, layer in enumerate(layers):
        layers[i] = LayerScale(layer, width, init)
    return layers


def remap_for_model(model, state_dict: dict) -> dict:
    """Align a checkpoint's keys with this model's LayerScale wrapping.

    Wrapping a layer renames every tensor under it:
        encoder.layers.layers.0.self_attn...  ->  ...0.layer.self_attn...
    so a checkpoint saved without LayerScale would otherwise load as a pile of
    "missing keys" and leave the model randomly initialised (which is exactly the
    trap this function exists to close). Both directions are handled: a LayerScale
    model accepts legacy keys, and a legacy model accepts LayerScale keys.
    """
    target_has_layer = any(".layer." in k for k in model.state_dict())
    src_has_layer = any(".layer." in k for k in state_dict)
    if target_has_layer == src_has_layer:
        return state_dict

    pair = (r"^((?:.*\.)?encoder\.layers\.layers\.\d+\.)", "layer.")
    dec = (r"^((?:.*\.)?decoder\.decoder\.layers\.\d+\.)", "layer.")
    out: dict = {}
    for key, value in state_dict.items():
        new_key = key
        for pattern, insert in (pair, dec):
            import re as _re

            m = _re.match(pattern, key)
            if m:
                new_key = (m.group(1) + insert + key[len(m.group(1)):]
                           if target_has_layer else m.group(1) + key[len(m.group(1)) + len(insert):])
                break
        out[new_key] = value
    return out


def gamma_summary(model) -> dict[str, float]:
    """Mean/max gain across every LayerScale in the model, for progress logging.

    Encoder and decoder gains are reported separately: the staged curriculum
    trains the decoder while the encoder is still frozen, so a single blended
    mean rose (0.01 -> 0.40) while every encoder gain sat untouched at 0.01 and
    made the frozen encoder look like it was strengthening.
    """
    per_kind: dict[str, list[float]] = {"encoder": [], "decoder": []}
    maxes = []
    for name, module in model.named_modules():
        if isinstance(module, LayerScale):
            value = float(module.gamma.detach().mean())
            maxes.append(float(module.gamma.detach().max()))
            kind = "decoder" if name.startswith("decoder") else "encoder"
            per_kind[kind].append(value)
    values = per_kind["encoder"] + per_kind["decoder"]
    if not values:
        return {}
    summary = {
        "gamma_mean": sum(values) / len(values),
        "gamma_max": max(maxes),
        "n_layerscaled": float(len(values)),
    }
    for kind, gains in per_kind.items():
        if gains:
            summary[f"gamma_{kind}_mean"] = sum(gains) / len(gains)
    return summary