"""Weight loading utilities for DeiTNetraOCR."""

from __future__ import annotations

from pathlib import Path

import torch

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


def _adapt_patch_embed(
    weight: torch.Tensor,
    in_channels: int,
    patch_size: int,
) -> torch.Tensor | None:
    """Fold DeiT's ``3 x 16 x 16`` patch kernel onto our ``C x 8 x 8`` grid.

    Two changes are needed to reuse the pretrained stem:
    * RGB -> grayscale by averaging the colour channels.
    * 16x16 -> PxP by averaging each ``f x f`` block, where ``f = 16 / P``.
      Averaging (not summing) keeps the response magnitude comparable to a
      single PxP kernel, so the positional embeddings keep their relative scale.

    Returns ``None`` when the source kernel cannot be folded onto the target
    (e.g. the target patch is larger than 16, or the channel counts differ in a
    way this function does not handle).
    """
    w = weight.detach().float()
    if w.dim() != 4:
        return None
    if w.shape[1] != in_channels:
        if w.shape[1] == 3 and in_channels == 1:
            w = w.mean(dim=1, keepdim=True)
        else:
            return None
    src = int(w.shape[-1])
    if src != patch_size:
        if patch_size <= 0 or src % patch_size:
            return None
        f = src // patch_size
        w = w.reshape(
            w.shape[0], w.shape[1], patch_size, f, patch_size, f
        ).mean(dim=(3, 5))
    return w


def _truncate_to(src: torch.Tensor, dst_shape: tuple[int, ...]) -> torch.Tensor | None:
    """Crop ``src`` to ``dst_shape`` when it is at least that large per dimension."""
    if tuple(src.shape) == tuple(dst_shape):
        return src
    out = src
    for dim, size in enumerate(dst_shape):
        if dim >= out.dim() or out.shape[dim] < size:
            return None
        out = out.narrow(dim, 0, size)
    return out


def load_encoder_weights(
    model: DeiTNetraOCR,
    path: str | Path,
    log,
    layer_scale: float | None = None,
) -> int:
    """Seed DeiTNetraOCR's encoder from a pretrained checkpoint.

    Two formats are accepted, detected from the keys:

    * **NetraOCR run** (``encoder.*`` / ``patchify.*`` / ``pos.*``) -- this
      project's own checkpoints. The shapes already match, so
      :func:`seed_encoder_from_native` copies everything as-is, including the
      trained patch stem and positional embedding. This is the way to use a
      NetraOCR-trained encoder as the teacher for a new run.
    * **DeiT-Small** (``blocks.*`` / ``patch_embed.*``) -- an ImageNet/timm
      checkpoint. DeiT-Small (12L, d384, 6 heads, patch16) and DeiTNetraOCR's
      encoder (6L, d384, 8 heads, patch8) share the two things that matter for a
      weight load:

    * Each attention block's in_proj is stored flat as ``(3*d, d) = (1152, 384)``
      regardless of head count, so q/k/v load cleanly into our 8-head module.
    * The MLP is a plain two-layer GELU block. DeiT's is 1536 wide and ours may
      be narrower; we crop the extra hidden units instead of leaving the FFN
      random.

    The patch stem (DeiT ``3ch/16x16`` vs our ``1ch/PxP`` native-resolution
    front-end) is adapted by :func:`_adapt_patch_embed`: colour channels are
    averaged and the 16x16 kernel is folded to the configured patch size. This
    keeps the pretrained low-level filters while preserving our 8x8 tokens.

    We take the first ``min(len(our layers), len(DeiT blocks))`` blocks. For the
    default 6-layer encoder that is the lower half of DeiT-Small (coarse
    features), which transfers better than the fine-grained top blocks.

    ``layer_scale`` overrides the encoder's LayerScale gain after seeding. The
    configured ``layer_scale_init`` (1e-2) is an *anti-collapse* value for
    training from scratch: it makes every block contribute only 1% of its output
    at step 0, which would damp the pretrained weights almost to nothing. Pass
    ``1.0`` to run the seeded blocks at full strength (the standard choice when
    fine-tuning a pretrained ViT), or a smaller value to keep some damping.
    ``None`` leaves the configured initialisation alone.
    """
    state = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    # Native NetraOCR checkpoints (this project's own runs) carry the encoder
    # under its final names; hand them to the drop-in seeder.
    if any(str(k).startswith(("encoder.", "patchify.")) for k in state):
        return seed_encoder_from_native(model, path, log, layer_scale=layer_scale)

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

    n_layers = len(model.encoder.layers.layers)
    deit_blocks = sum(
        1 for k in state if k.startswith("blocks.") and k.endswith(".attn.qkv.weight")
    )
    n_blocks = min(n_layers, deit_blocks) if deit_blocks else n_layers
    remap: dict[str, torch.Tensor] = {}
    for i in range(n_blocks):
        p = f"encoder.layers.layers.{i}."
        for dkey, okey in block_map(i).items():
            if (dkey in state and okey in own_legacy
                    and tuple(state[dkey].shape) == tuple(own_legacy[okey].shape)):
                remap[okey] = state[dkey]
        # FFN: load (and crop to our hidden width) instead of staying random.
        for dkey, okey in (
            (f"blocks.{i}.mlp.fc1.weight", p + "linear1.weight"),
            (f"blocks.{i}.mlp.fc1.bias", p + "linear1.bias"),
            (f"blocks.{i}.mlp.fc2.weight", p + "linear2.weight"),
            (f"blocks.{i}.mlp.fc2.bias", p + "linear2.bias"),
        ):
            if dkey in state and okey in own_legacy:
                value = _truncate_to(state[dkey], tuple(own_legacy[okey].shape))
                if value is not None:
                    remap[okey] = value

    # Patch stem: fold DeiT's 3x16x16 kernel onto our 1ch/PxP grid.
    stem_loaded = False
    pe_key, pe_bias = "patch_embed.proj.weight", "patch_embed.proj.bias"
    okey = "patchify.proj.weight"
    if pe_key in state and okey in own_legacy:
        folded = _adapt_patch_embed(
            state[pe_key], own_legacy[okey].shape[1], own_legacy[okey].shape[-1]
        )
        if folded is not None and tuple(folded.shape) == tuple(own_legacy[okey].shape):
            remap[okey] = folded.to(own_legacy[okey].dtype)
            stem_loaded = True
            okey_b = "patchify.proj.bias"
            if (pe_bias in state and okey_b in own_legacy
                    and tuple(state[pe_bias].shape) == tuple(own_legacy[okey_b].shape)):
                remap[okey_b] = state[pe_bias]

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
    
    model.load_state_dict(remap, strict=False)
    n_params = sum(v.numel() for v in remap.values())
    ffn_note = "FFN cropped" if any(k.endswith("linear1.weight") for k in remap) else "FFN random"
    log(f"  encoder seeded from {Path(path).name}: {len(remap)} tensors, "
        f"{n_params:,} params ({100*n_params/sum(p.numel() for p in model.encoder.parameters()):.0f}% of encoder); "
        f"stem={'adapted' if stem_loaded else 'random'}, {ffn_note}")
    if "dist_token" in state:
        log("  distilled DeiT checkpoint: cls_token/dist_token/pos_embed/heads excluded")

    _apply_layer_scale(model, layer_scale, log)
    return len(remap)


def _apply_layer_scale(model: DeiTNetraOCR, layer_scale: float | None, log) -> None:
    """Optionally overwrite the encoder's LayerScale gain after seeding."""
    if layer_scale is None:
        return
    from ..model.layerscale import LayerScale

    gammas = [m for m in model.encoder.modules() if isinstance(m, LayerScale)]
    if not gammas:
        log(f"  layer_scale={layer_scale:g} requested but the encoder has no LayerScale")
        return
    with torch.no_grad():
        for g in gammas:
            g.gamma.fill_(float(layer_scale))
    log(f"  encoder LayerScale gamma set to {layer_scale:g} "
        f"({len(gammas)} blocks)")


def seed_encoder_from_native(
    model: DeiTNetraOCR,
    path: str | Path,
    log,
    layer_scale: float | None = None,
) -> int:
    """Seed the encoder, patch stem and positional embedding from a NetraOCR run.

    Checkpoints written by this project (``deitnetra.cli.train`` or the Netra
    warm-start runs) already use ``patchify.*`` / ``pos.*`` / ``encoder.*`` with
    the same shapes as the model, so they are a drop-in seed: no folding or
    cropping, every tensor is copied. That makes the NetraOCR-trained encoder the
    teacher for the new run instead of an ImageNet (timm/DeiT) checkpoint.

    Keys are matched by name *and* shape, accepting both the LayerScale-wrapped
    spelling (``...layers.0.layer.self_attn...``) and the legacy unwrapped one,
    so an older checkpoint still seeds fully. The decoder is deliberately left
    alone: only the front-end and encoder transfer.
    """
    state = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    own = model.state_dict()
    # Both spellings: key -> the name this model actually stores the tensor under.
    target: dict[str, str] = {}
    for key in own:
        target[key] = key
        if ".layer." in key:
            target.setdefault(key.replace(".layer.", "."), key)

    prefixes = ("encoder.", "patchify.", "pos.")
    remap: dict[str, torch.Tensor] = {}
    skipped_shape = 0
    for key, value in state.items():
        if not key.startswith(prefixes):
            continue
        dest = target.get(key)
        if dest is None:
            continue
        if tuple(own[dest].shape) != tuple(value.shape):
            skipped_shape += 1
            continue
        remap[dest] = value

    if not remap:
        raise SystemExit(
            f"{path}: no encoder/patchify/pos tensors match this model -- "
            f"is it a NetraOCR checkpoint built with the same config?"
        )

    model.load_state_dict(remap, strict=False)
    n_params = sum(v.numel() for v in remap.values())
    total = sum(
        v.numel() for k, v in own.items()
        if k.startswith(("encoder.", "patchify.", "pos."))
    )
    log(f"  encoder seeded from NetraOCR run {Path(path).name}: {len(remap)} tensors, "
        f"{n_params:,} params ({100 * n_params / total:.0f}% of encoder); "
        f"patch stem + pos emb included"
        + (f", {skipped_shape} tensors skipped (shape mismatch)" if skipped_shape else ""))
    _apply_layer_scale(model, layer_scale, log)
    return len(remap)


def seed_decoder_from_native(model: DeiTNetraOCR, path: str | Path, log) -> int:
    """Seed the decoder from a checkpoint this project wrote (``decoder.*`` keys).

    The pretrained-decoder stage needs a decoder that has actually seen Khmer, not
    a random one. Checkpoints from this project store the decoder under its final
    names, so they copy 1:1 like :func:`seed_encoder_from_native`. The encoder is
    deliberately left alone so the two seeds can come from the same file without
    clobbering each other.

    Every decoder tensor the model owns must be present (name *and* shape), or the
    load aborts: a partially seeded decoder is worse than a random one because it
    looks like a successful warm start.
    """
    state = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    own = model.state_dict()
    target: dict[str, str] = {}
    for key in own:
        target[key] = key
        if ".layer." in key:
            target.setdefault(key.replace(".layer.", "."), key)

    remap: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    for key, value in own.items():
        if not key.startswith("decoder."):
            continue
        legacy = key.replace(".layer.", ".")
        source = key if key in state else (legacy if legacy in state else None)
        if source is None:
            # Checkpoints from before the decoder LayerScale wrap have no gamma;
            # keep the config initialisation instead of failing the whole seed.
            if key.endswith(".gamma"):
                continue
            missing.append(key)
            continue
        tensor = state[source]
        if tuple(tensor.shape) != tuple(value.shape):
            # Positional tables are sized by max_decode_len; crop the longer one.
            if (key.endswith("pos_emb") and tensor.dim() == 2
                    and value.dim() == 2 and tensor.shape[1] == value.shape[1]
                    and tensor.shape[0] >= value.shape[0]):
                tensor = tensor[: value.shape[0]]
            else:
                missing.append(key)
                continue
        remap[key] = tensor

    if missing:
        raise SystemExit(
            f"{path}: incomplete decoder seed -- {len(missing)} decoder tensors "
            f"missing or mis-shaped: {missing[:5]}"
        )

    model.load_state_dict(remap, strict=False)
    n_params = sum(v.numel() for v in remap.values())
    total = sum(v.numel() for k, v in own.items() if k.startswith("decoder."))
    log(f"  decoder seeded from NetraOCR run {Path(path).name}: {len(remap)} tensors, "
        f"{n_params:,} params ({100 * n_params / total:.0f}% of decoder)")
    return len(remap)


def load_decoder_weights(model: DeiTNetraOCR, path: str | Path, log) -> int:
    """Copy a Netra-family decoder into DeiTNetraOCR.

    Netra names its decoder `dec.*`; DeiTNetraOCR names it `decoder.*`. Verified: 40
    tensors, 6,545,461 parameters on both sides, every shape identical. Unmatched or
    mis-shaped tensors abort rather than silently leaving a randomly initialised
    decoder in place.

    A checkpoint written by this project (``decoder.*``) is handled by
    :func:`seed_decoder_from_native` and copies 1:1.
    """
    state = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    if any(str(key).startswith("decoder.") for key in state):
        return seed_decoder_from_native(model, path, log)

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
    
    model.load_state_dict(remap, strict=False)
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