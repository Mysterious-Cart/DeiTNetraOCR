"""Encoder health diagnostics.

Hooks every encoder layer and records the mean L2 norm of its output
activations plus the pairwise cosine similarity between token positions
(reusing :func:`deitnetra.model.collapse.memory_pairwise_cosine`). The
patch-token embeddings are measured the same way so a collapse can be
attributed to the patchifier or to the transformer stack.

Never raises: any failure is returned as ``{"error": "..."}``.
"""

from __future__ import annotations

from typing import Any

import torch

from ..model.collapse import memory_pairwise_cosine

__all__ = ["encoder_stats"]


def _as_tensor(output: Any) -> torch.Tensor | None:
    """Return the tensor carried by a hook output (bare tensor or tuple)."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def _layer_stats(out: torch.Tensor) -> dict[str, float]:
    """Mean L2 norm and off-diagonal pairwise cosine for one layer output (1,S,D)."""
    x = out.detach().float()
    if x.dim() == 3:
        vec = x[0]
    elif x.dim() == 2:
        vec = x
    else:
        vec = x.reshape(-1, x.shape[-1])
    if vec.numel() == 0 or vec.shape[0] == 0:
        return {"norm": 0.0, "cos": 0.0}
    return {
        "norm": float(vec.norm(dim=-1).mean().item()),
        "cos": memory_pairwise_cosine(x),
    }


@torch.no_grad()
def encoder_stats(model: Any, image: torch.Tensor) -> dict:
    """Per-layer encoder norms/cosines plus patch-token stats for one image.

    Args:
        model: a ``DeiTNetraOCR`` instance.
        image: ``(C, H, W)`` or ``(1, H, W)`` native-resolution tensor.

    Returns:
        ``{"encoder_layer_norms": [...], "encoder_layer_cos": [...],
        "patch_norm": float, "patch_cos": float, "memory_tokens": int}``,
        or ``{"error": "..."}`` on any failure.
    """
    handles: list[Any] = []
    was_training: bool | None = None
    try:
        was_training = bool(model.training)
        model.eval()

        device = next(model.parameters()).device
        x = image.detach().float().to(device) if torch.is_tensor(image) else image

        captures: list[dict[str, float]] = []

        def make_hook(sink: list[dict[str, float]]):
            def hook(_module, _args, output):
                out = _as_tensor(output)
                if out is None:
                    return
                sink.append(_layer_stats(out))

            return hook

        for layer in model.encoder.layers.layers:
            handles.append(layer.register_forward_hook(make_hook(captures)))

        tokens, _h_tok, _w_tok = model.patchify.forward_with_grid(x)
        patch = _layer_stats(tokens)

        memory, _mask = model.encode_batch([x])

        return {
            "encoder_layer_norms": [float(c["norm"]) for c in captures],
            "encoder_layer_cos": [float(c["cos"]) for c in captures],
            "patch_norm": float(patch["norm"]),
            "patch_cos": float(patch["cos"]),
            "memory_tokens": int(memory.shape[1]),
        }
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
