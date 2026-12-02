"""Weight loading utilities for DeiTNetraOCR."""

from __future__ import annotations

from pathlib import Path

import torch

from ..config import ModelConfig
from ..model.model import DeiTNetraOCR
from ..model.layerscale import remap_for_model


def _unwrap_state_dict(state):
    """Return the inner model state dict from a raw or wrapped checkpoint."""
    if not isinstance(state, dict):
        return state
    for key in ("model_state_dict", "model"):
        inner = state.get(key)
        if isinstance(inner, dict):
            return inner
    return state


def load_encoder_weights(model: DeiTNetraOCR, path: str | Path, log) -> int:
    """Seed DeiTNetraOCR's random encoder from a pretrained ViT (DeiT-Small) checkpoint.

    DeiT-Small (12L, d384, 6 heads, patch16) and DeiTNetraOCR's encoder (6L, d384, 8 heads,
    patch8) share the one thing that matters for a weight load: each attention block's
    in_proj is stored flat as (3*d, d)=(1152, 384) regardless of head count, so the
    q/k/v projections load cleanly into our 8-head MultiheadAttention. LayerNorm and
    out_proj shapes match too. Only the FFN (DeiT fc1/fc2 are 1536 vs our 1024) and the
    patch embedding (DeiT 3ch/patch16/fixed-224 vs our 1ch/patch8/native-res) cannot
    load and stay random — that is deliberate, so native resolution and the 1-channel
    front-end are preserved (we seed the *representation*, not the front-end).

    We take the first 6 of DeiT's 12 blocks (the lower blocks are the coarse/low-freq
    features; the higher ones are fine-grained and less transferable to a new task).
    """
    state = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def block_map(i: int) -> dict:
        p = f"encoder.layers.layers.{i}."
        return {
            f"blocks.{i}.attn.qkv.weight": p + "self_attn.in_proj_weight",
            f"blocks.{i}.attn.qkv.bias":   p + "self_attn.in_proj_bias",
            f"blocks.{i}.attn.proj.weight": p + "self_attn.out_proj.weight",
            f"blocks.{i}.attn.proj.bias":  p + "self_attn.out_proj.bias",
            f"blocks.{i}.norm1.weight":    p + "norm1.weight",
            f"blocks.{i}.norm1.bias":      p + "norm1.bias",
            f"blocks.{i}.norm2.weight":    p + "norm2.weight",
            f"blocks.{i}.norm2.bias":      p + "norm2.bias",
        }

    own = model.state_dict()
    # LayerScale wraps each layer, which renames every tensor under it
    # (...layers.0.self_attn... becomes ...layers.0.layer.self_attn...). Expose the
    # unwrapped spelling as well, otherwise every okey lookup below misses and the
    # encoder silently seeds 2 tensors instead of 50 -- a random encoder that looks
    # like a successful warm start.
    own_legacy = dict(own)
    for _k, _v in own.items():
        if ".layer." in _k:
            own_legacy.setdefault(_k.replace(".layer.", "."), _v)

    n_layers = model.encoder.layers.layers.__len__()  # 6
    remap: dict[str, torch.Tensor] = {}
    for i in range(min(6, n_layers)):
        for dkey, okey in block_map(i).items():
            if (dkey in state and okey in own_legacy
                    and tuple(state[dkey].shape) == tuple(own_legacy[okey].shape)):
                remap[okey] = state[dkey]
    # final norm
    for dkey, okey in [("norm.weight", "encoder.final_norm.weight"),
                       ("norm.bias", "encoder.final_norm.bias")]:
        if (dkey in state and okey in own_legacy
                and tuple(state[dkey].shape) == tuple(own_legacy[okey].shape)):
            remap[okey] = state[dkey]

    if not remap:
        raise SystemExit(f"{path}: no transferable encoder tensors found -- not a DeiT checkpoint?")

    # Apply remapping for LayerScale
    remap = remap_for_model(model, remap)
    
    missing, _ = model.load_state_dict(remap, strict=False)
    n_params = sum(v.numel() for v in remap.values())
    log(f"  encoder seeded from {Path(path).name}: {len(remap)} tensors, "
        f"{n_params:,} params ({100*n_params/sum(p.numel() for p in model.encoder.parameters()):.0f}% of encoder); "
        f"FFN + patch-emb stay random")
    if "dist_token" in state:
        log("  distilled DeiT checkpoint: cls_token/dist_token/pos_embed/heads excluded")
    return len(remap)


def load_decoder_weights(model: DeiTNetraOCR, path: str | Path, log) -> int:
    """Copy a Netra-family decoder into DeiTNetraOCR.

    Netra names its decoder `dec.*`; DeiTNetraOCR names it `decoder.*`. Verified: 40
    tensors, 6,545,461 parameters on both sides, every shape identical. Unmatched or
    mis-shaped tensors abort rather than silently leaving a randomly initialised
    decoder in place.
    """
    state = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    own = model.state_dict()
    # LayerScale wraps each layer, which renames every tensor under it
    # (...layers.0.self_attn... becomes ...layers.0.layer.self_attn...). Expose the
    # unwrapped spelling as well, otherwise every okey lookup below misses and the
    # decoder silently seeds 2 tensors instead of 40 -- a random decoder that looks
    # like a successful warm start.
    own_legacy = dict(own)
    for _k, _v in own.items():
        if ".layer." in _k:
            own_legacy.setdefault(_k.replace(".layer.", "."), _v)

    n_layers = len(model.decoder.decoder.layers)
    pairs: list[tuple[str, str]] = [
        # Published Netra checkpoint (top-level model_state_dict, `dec.*`).
        ("dec.tok_emb.weight", "decoder.tok_emb.weight"),
        ("dec.pos_emb", "decoder.pos_emb"),
        ("dec.out_proj.weight", "decoder.out_proj.weight"),
        ("dec.out_proj.bias", "decoder.out_proj.bias"),
        # Legacy Netra/CrPuOCR spelling.
        ("dec.emb.weight", "decoder.tok_emb.weight"),
        ("dec.pos_emb.weight", "decoder.pos_emb"),
        ("dec.final_norm.weight", "decoder.decoder.norm.weight"),
        ("dec.final_norm.bias", "decoder.decoder.norm.bias"),
        ("dec.proj.weight", "decoder.out_proj.weight"),
        ("dec.proj.bias", "decoder.out_proj.bias"),
    ]
    layer_suffixes = (
        "self_attn.in_proj_weight", "self_attn.in_proj_bias",
        "self_attn.out_proj.weight", "self_attn.out_proj.bias",
        "multihead_attn.in_proj_weight", "multihead_attn.in_proj_bias",
        "multihead_attn.out_proj.weight", "multihead_attn.out_proj.bias",
        "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias",
        "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
        "norm3.weight", "norm3.bias",
    )
    legacy_suffix = {
        "linear1.weight": "ffn.fc1.weight", "linear1.bias": "ffn.fc1.bias",
        "linear2.weight": "ffn.fc2.weight", "linear2.bias": "ffn.fc2.bias",
    }
    for i in range(n_layers):
        for suffix in layer_suffixes:
            okey = f"decoder.decoder.layers.{i}.{suffix}"
            pairs.append((f"dec.decoder.layers.{i}.{suffix}", okey))
            pairs.append(
                (f"dec.layers.{i}.{legacy_suffix.get(suffix, suffix)}", okey)
            )

    remap: dict[str, torch.Tensor] = {}
    for dkey, okey in pairs:
        if (dkey in state and okey in own_legacy
                and tuple(state[dkey].shape) == tuple(own_legacy[okey].shape)):
            remap[okey] = state[dkey]

    expected = {okey for _, okey in pairs if okey in own_legacy}
    missing = expected - set(remap)
    if missing:
        raise SystemExit(
            f"{path}: incomplete decoder seed -- {len(missing)}/{len(expected)} "
            f"tensors missing or mis-shaped: {sorted(missing)[:5]}"
        )

    # Apply remapping for LayerScale
    remap = remap_for_model(model, remap)
    
    missing, _ = model.load_state_dict(remap, strict=False)
    n_params = sum(v.numel() for v in remap.values())
    log(f"  decoder seeded from {Path(path).name}: {len(remap)} tensors, "
        f"{n_params:,} params ({100*n_params/sum(p.numel() for p in model.decoder.parameters()):.0f}% of decoder)")
    return len(remap)


def load_bilstm_weights(model: DeiTNetraOCR, path: str | Path, log) -> int:
    """Copy Netra's ``context_bilstm`` into our optional BiLSTM.

    Netra stores a one-layer bidirectional LSTM with input width 384 and hidden
    width 192 per direction. Our module is identical, so the eight tensors map
    by name only: ``context_bilstm.<suffix>`` -> ``encoder_bilstm.lstm.<suffix>``.
    """
    if getattr(model, "encoder_bilstm", None) is None:
        raise SystemExit(
            f"{path}: no BiLSTM in this model -- pass --bilstm "
            f"(or set model.use_bilstm)"
        )

    state = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    own = model.state_dict()
    own_legacy = dict(own)
    for _k, _v in own.items():
        if ".layer." in _k:
            own_legacy.setdefault(_k.replace(".layer.", "."), _v)

    prefix = "context_bilstm."
    remap: dict[str, torch.Tensor] = {}
    for dkey, value in state.items():
        if not dkey.startswith(prefix):
            continue
        okey = "encoder_bilstm.lstm." + dkey[len(prefix):]
        if (okey in own_legacy
                and tuple(value.shape) == tuple(own_legacy[okey].shape)):
            remap[okey] = value

    expected = {k for k in own_legacy if k.startswith("encoder_bilstm.lstm.")}
    missing = expected - set(remap)
    if missing:
        raise SystemExit(
            f"{path}: incomplete BiLSTM seed -- {len(missing)}/{len(expected)} "
            f"tensors missing or mis-shaped: {sorted(missing)[:5]}"
        )

    remap = remap_for_model(model, remap)
    model.load_state_dict(remap, strict=False)
    n_params = sum(v.numel() for v in remap.values())
    log(f"  BiLSTM seeded from {Path(path).name}: {len(remap)} tensors, "
        f"{n_params:,} params")
    return len(remap)