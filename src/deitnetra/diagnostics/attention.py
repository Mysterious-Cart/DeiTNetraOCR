"""Decoder cross-attention diagnostics.

Greedy-decodes one line and records the deepest decoder layer's cross-attention
over the encoder memory, averaged over heads and decode steps. The ``S`` memory
tokens are folded back onto the patch grid from
:meth:`PatchTokenizer.forward_with_grid`, resized to the input image and saved
as a ``jet`` heatmap, an alpha-blended overlay, and the raw vector as ``.npy``.

Attention is recomputed from ``in_proj_weight`` in a forward pre-hook, so the
same path works for ``nn.MultiheadAttention`` and ``QKNormMHA`` (the latter
applies its per-head ``q_norm``/``k_norm`` exactly like the real forward).

Never raises: any failure is returned as ``{"error": "..."}``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

__all__ = ["capture_attention"]


def _split_heads(module: Any, x: torch.Tensor) -> torch.Tensor:
    """(T, B, E) -> (B, H, T, hd), matching ``attn.QKNormMHA._split_heads``."""
    t, b, _ = x.shape
    nh = int(module.num_heads)
    hd = int(module.embed_dim) // nh
    return x.reshape(t, b * nh, hd).transpose(0, 1).reshape(b, nh, t, hd)


def _attention_probs(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recompute cross-attention probabilities ``(B, H, T, S)`` for one module.

    Mirrors the recompute-from-q/k path in ``model/collapse.py``: project with
    ``in_proj_weight``, apply per-head q/k norm when present, scale by
    ``sqrt(head_dim)``, mask padded keys, and softmax over the source axis.
    """
    e = int(module.embed_dim)
    nh = int(module.num_heads)
    hd = e // nh
    weight = module.in_proj_weight
    bias = getattr(module, "in_proj_bias", None)

    q = F.linear(query, weight[:e], None if bias is None else bias[:e])
    kv = F.linear(key, weight[e:], None if bias is None else bias[e:])
    k, _v = kv.chunk(2, dim=-1)

    q = _split_heads(module, q)
    k = _split_heads(module, k)

    if hasattr(module, "q_norm") and hasattr(module, "k_norm"):
        q = module.q_norm(q)
        k = module.k_norm(k)

    scores = torch.matmul(q, k.transpose(-2, -1)).float() / math.sqrt(hd)
    if key_padding_mask is not None:
        keep = ~key_padding_mask.bool()[:, None, None, :]
        scores = scores.masked_fill(~keep, float("-inf"))
        # A fully masked row would softmax to NaN; fall back to uniform.
        dead = ~keep.any(dim=-1, keepdim=True)
        if bool(dead.any()):
            scores = torch.where(
                dead.expand_as(scores),
                torch.zeros_like(scores),
                scores,
            )
    probs = torch.nan_to_num(scores.softmax(dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
    return probs


def _deepest_cross_attention(model: Any):
    """Return the cross-attention module of the deepest decoder layer."""
    layers = list(model.decoder.decoder.layers)
    for layer in reversed(layers):
        module = getattr(layer, "multihead_attn", None)
        if module is not None and hasattr(module, "in_proj_weight"):
            return module
    raise RuntimeError("no cross-attention module found on the decoder")


def _install_attention_hook(module: Any, sink: list[np.ndarray]):
    """Record head-averaged attention rows for the newest query position."""

    def pre_hook(_module, args, kwargs):
        q_in = kwargs.get("query", args[0] if len(args) > 0 else None)
        k_in = kwargs.get("key", args[1] if len(args) > 1 else None)
        if q_in is None or k_in is None or q_in is k_in:
            return
        kp = kwargs.get("key_padding_mask", args[3] if len(args) > 3 else None)
        probs = _attention_probs(module, q_in, k_in, kp)
        # (B, H, S) at the last query position -> average heads -> (S,)
        row = probs[:, :, -1, :].mean(dim=1)[0].detach().float().cpu().numpy()
        sink.append(row)

    return module.register_forward_pre_hook(pre_hook, with_kwargs=True)


def _tokens_to_grid(
    vector: np.ndarray,
    h_tok: int,
    w_tok: int | None = None,
) -> np.ndarray:
    """Fold an ``(S,)`` attention vector onto the patch grid.

    When ``w_tok`` is known (the real patch-grid width), keep that width and
    crop rows so truncated sequences do not reflow into the wrong columns:
    ``h = ceil(S / w_tok)``. Without ``w_tok``, fall back to the legacy
    ``ceil(S / h_tok)`` width.
    """
    v = np.nan_to_num(np.asarray(vector, dtype=np.float32).ravel(), nan=0.0)
    s = int(v.size)
    if s == 0:
        return np.zeros((1, 1), dtype=np.float32)
    if w_tok is None:
        h = max(1, min(int(h_tok), s))
        w = max(1, int(math.ceil(s / h)))
    else:
        w = max(1, int(w_tok))
        h = max(1, min(int(h_tok), int(math.ceil(s / w))))
    buf = np.zeros(h * w, dtype=np.float32)
    n = min(s, h * w)
    buf[:n] = v[:n]
    return buf.reshape(h, w)


def _normalize01(values: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]; a constant field maps to zeros."""
    a = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(a.min()) if a.size else 0.0
    hi = float(a.max()) if a.size else 0.0
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def _jet(values: np.ndarray) -> np.ndarray:
    """Approximate ``jet`` colormap: [0, 1] -> (..., 3) RGB in [0, 1]."""
    x = np.clip(np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _base_gray(image: Any) -> np.ndarray:
    """``(1, H, W)`` image -> ``(H, W, 3)`` grayscale RGB in [0, 1]."""
    if torch.is_tensor(image):
        arr = image.detach().float().cpu().numpy()
    else:
        arr = np.asarray(image, dtype=np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"expected a (1,H,W) image, got shape {tuple(arr.shape)}")
    return np.repeat(_normalize01(arr)[:, :, None], 3, axis=2)


def _captions(tokenizer: Any, token_ids: list[int]) -> str | None:
    if tokenizer is None:
        return None
    try:
        return tokenizer.decode(list(token_ids))
    except Exception:  # noqa: BLE001 — caption is decorative
        return None


@torch.no_grad()
def capture_attention(
    model: Any,
    image: torch.Tensor,
    tokenizer: Any,
    out_dir: str | Path,
    epoch: int,
    sample_idx: int,
    max_steps: int = 16,
) -> dict:
    """Decode one line and save cross-attention artifacts for it.

    Args:
        model: a ``DeiTNetraOCR`` instance.
        image: ``(1, H, W)`` native-resolution tensor.
        tokenizer: accepted for API symmetry; used for an optional caption.
        out_dir: run directory; artifacts go under ``attention/epoch_XXXX/``.
        epoch: epoch number used in the directory name.
        sample_idx: dev-sample index used in the file names.
        max_steps: greedy-decode cap (also stops on EOS).

    Returns:
        ``{"heatmap": path, "overlay": path, "matrix": path,
        "grid": [h, w], "steps": int}`` (plus an optional ``caption``), or
        ``{"error": "..."}`` on any failure.
    """
    was_training: bool | None = None
    handles: list[Any] = []
    try:
        was_training = bool(model.training)
        model.eval()

        device = next(model.parameters()).device
        x = image.detach().float().to(device) if torch.is_tensor(image) else image

        memory, mask = model.encode_batch([x])
        _tokens, h_tok, w_tok = model.patchify.forward_with_grid(x)
        s_len = int(memory.shape[1])
        if s_len == 0:
            raise RuntimeError("encoder produced no memory tokens")

        module = _deepest_cross_attention(model)
        sink: list[np.ndarray] = []
        handles.append(_install_attention_hook(module, sink))

        bos_id = int(getattr(model.config, "sos_id", 2))
        eos_id = int(getattr(model.config, "eos_id", 3))

        generated: list[int] = [bos_id]
        rows: list[np.ndarray] = []
        for _ in range(max(1, int(max_steps))):
            tgt = torch.tensor([generated], dtype=torch.long, device=memory.device)
            logits = model.decoder(tgt, memory, mask)
            if sink:
                rows.append(sink[-1])
                sink.clear()
            nxt = int(logits[0, -1].argmax().item())
            if nxt == eos_id:
                break
            generated.append(nxt)

        if not rows:
            raise RuntimeError("attention capture produced no weights")

        vector = np.mean(np.stack([r.astype(np.float32) for r in rows]), axis=0)
        vector = np.asarray(vector, dtype=np.float32).ravel()[:s_len]

        grid = _tokens_to_grid(vector, h_tok, w_tok)
        h, w = int(grid.shape[0]), int(grid.shape[1])

        # Target size is the input line image in pixels (W, H).
        img_h, img_w = int(x.shape[-2]), int(x.shape[-1])

        heat_small = _jet(_normalize01(grid))
        heat_pil = Image.fromarray(
            np.round(heat_small * 255.0).clip(0, 255).astype(np.uint8), mode="RGB"
        ).resize((img_w, img_h), Image.BILINEAR)

        heat_arr = np.asarray(heat_pil, dtype=np.float32) / 255.0
        base = _base_gray(x)
        if base.shape[:2] != (img_h, img_w):
            base = np.stack(
                [
                    np.asarray(
                        Image.fromarray(
                            np.round(base[:, :, c] * 255.0).astype(np.uint8), mode="L"
                        ).resize((img_w, img_h), Image.BILINEAR),
                        dtype=np.float32,
                    )
                    / 255.0
                    for c in range(3)
                ],
                axis=-1,
            )
        overlay = np.clip(0.55 * base + 0.45 * heat_arr, 0.0, 1.0)

        out_root = Path(out_dir) / "attention" / f"epoch_{int(epoch):04d}"
        out_root.mkdir(parents=True, exist_ok=True)
        heatmap_path = out_root / f"sample_{int(sample_idx)}_heatmap.png"
        overlay_path = out_root / f"sample_{int(sample_idx)}_overlay.png"
        matrix_path = out_root / f"sample_{int(sample_idx)}_attention.npy"

        heat_pil.save(heatmap_path)
        Image.fromarray(
            np.round(overlay * 255.0).clip(0, 255).astype(np.uint8), mode="RGB"
        ).save(overlay_path)
        np.save(matrix_path, grid.reshape(-1).astype(np.float32))

        result = {
            "heatmap": str(heatmap_path),
            "overlay": str(overlay_path),
            "matrix": str(matrix_path),
            "grid": [h, w],
            "steps": int(len(rows)),
            "tokens": [int(t) for t in generated[1:]],
        }
        caption = _captions(tokenizer, generated)
        if caption is not None:
            result["caption"] = caption
        return result
    except Exception as exc:  # noqa: BLE001 — a diagnostic must never kill training
        return {"error": str(exc)}
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        if was_training is not None:
            try:
                model.train(was_training)
            except Exception:  # noqa: BLE001
                pass
