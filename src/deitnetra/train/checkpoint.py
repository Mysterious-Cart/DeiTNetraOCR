"""Checkpointing utilities for DeiTNetraOCR."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import Config
from ..model.layerscale import remap_for_model

# Model fields whose value must match for a resume to be meaningful. This
# includes every field that changes tensor shapes (stem depth, positional
# table sizes, decoder length) as well as widths and layer counts.
_RESUME_FIELDS = (
    "vocab_size", "d_model", "nhead", "num_encoder_layers", "num_decoder_layers",
    "dim_feedforward", "dropout", "patch_size", "stem_layers", "in_channels",
    "max_tokens_per_line", "max_factor", "max_decode_len", "enc_d_model",
    "enc_layers", "mem_proj", "pos_max_h", "pos_max_w", "use_bilstm",
    "bilstm_layers", "qk_norm", "layer_scale_init",
)


def _numpy_rng_state() -> dict[str, Any]:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "name": name,
        "keys": keys.tolist(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _set_numpy_rng_state(state: dict[str, Any]) -> None:
    np.random.set_state((
        state["name"],
        np.array(state["keys"], dtype=np.uint32),
        int(state["pos"]),
        int(state["has_gauss"]),
        float(state["cached_gaussian"]),
    ))


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, Torch, and (if present) CUDA RNG state."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": _numpy_rng_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _byte_tensor(value: Any) -> torch.Tensor:
    """Coerce a saved RNG state to a CPU uint8 tensor.

    ``torch.load(..., map_location=device)`` moves every tensor in the
    checkpoint - including the CPU RNG state - to CUDA, while both
    ``torch.set_rng_state`` and ``torch.cuda.set_rng_state`` require a CPU
    ``ByteTensor``. Coercing here makes a CPU run resumable on the GPU (and
    vice versa).
    """
    if torch.is_tensor(value):
        return value.detach().to(device="cpu", dtype=torch.uint8)
    return torch.as_tensor(value, dtype=torch.uint8)


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore RNG state produced by :func:`capture_rng_state`."""
    if not state:
        return
    if "python" in state:
        random.setstate(tuple(state["python"]))
    if "numpy" in state:
        _set_numpy_rng_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(_byte_tensor(state["torch"]))
    if "cuda" in state and torch.cuda.is_available():
        saved = list(state["cuda"] or [])
        for index, item in enumerate(saved[: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(_byte_tensor(item), index)


def resolve_resume_path(out_dir: str | Path, resume: str | None) -> Path | None:
    """Resolve ``--resume`` to a checkpoint path.

    ``None`` means a fresh run; ``auto`` selects ``<out_dir>/last.pth`` and
    raises when it is missing. A relative custom path resolves under ``out_dir``.
    """
    if resume is None or str(resume).strip().lower() in ("", "none"):
        return None
    out_dir = Path(out_dir)
    if str(resume).strip().lower() == "auto":
        path = out_dir / "last.pth"
        if not path.exists():
            raise FileNotFoundError(f"--resume auto: no checkpoint at {path}")
        return path
    path = Path(resume)
    return path if path.is_absolute() else out_dir / path


def validate_resume_config(model: Any, saved_config: dict[str, Any]) -> None:
    """Raise when the checkpoint's model shape differs from this model."""
    saved = saved_config.get("model", {}) if isinstance(saved_config, dict) else {}
    current = getattr(model, "config", None)
    current = getattr(current, "__dict__", {})
    mismatched = {
        key: (saved[key], current.get(key))
        for key in _RESUME_FIELDS
        if key in saved and saved[key] != current.get(key)
    }
    if mismatched:
        details = ", ".join(f"{k}: ckpt={v[0]!r} model={v[1]!r}" for k, v in mismatched.items())
        raise ValueError(f"resume config mismatch ({details})")


def restore_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
    specs: list[tuple[float, float]],
) -> None:
    """Re-apply ``(lr, lr_scale)`` after ``load_state_dict`` overwrote them.

    ``Optimizer.load_state_dict`` replaces every param group with the saved
    one, including its old ``lr`` and custom keys such as ``lr_scale``. That
    silently discards LR overrides (dashboard staged LRs, CLI flags, config
    changes) when resuming. Re-applying the intended values keeps the restored
    Adam moments while honouring the new learning rates.
    """
    for group, (lr_value, lr_scale) in zip(optimizer.param_groups, specs):
        group["lr"] = float(lr_value)
        group["lr_scale"] = float(lr_scale)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    config: Config,
    epoch: int,
    loss: float,
    optimizer: torch.optim.Optimizer | None = None,
    is_best: bool = False,
    best_cer: float | None = None,
    global_step: int = 0,
    rng_state: dict[str, Any] | None = None,
) -> None:
    """Save a training checkpoint with resume metadata.

    Args:
        path: Path to save checkpoint.
        model: Model to save.
        config: Configuration.
        epoch: Zero-based epoch.
        loss: Current loss/metric.
        optimizer: Optimizer state.
        is_best: Whether this is the best checkpoint.
        best_cer: Best dev CER so far (defaults to ``loss``).
        global_step: Optimizer steps completed.
        rng_state: Pre-captured RNG state; captured lazily when omitted.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model = getattr(model, "_orig_mod", model)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "model": config.model.__dict__,
            "train": config.train.__dict__,
            "data": config.data.__dict__,
            "tokenizer": config.tokenizer.__dict__,
        },
        "epoch": epoch,
        "loss": loss,
        "is_best": is_best,
        "best_cer": loss if best_cer is None else best_cer,
        "global_step": int(global_step),
        "rng_state": capture_rng_state() if rng_state is None else rng_state,
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    # Write atomically: a crash mid-write must not truncate last.pth.
    tmp = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)

    summary = {
        "epoch": epoch,
        "loss": loss,
        "is_best": is_best,
        "best_cer": checkpoint["best_cer"],
        "global_step": checkpoint["global_step"],
        "path": str(path),
    }
    json_tmp = path.with_suffix(".json.tmp")
    with open(json_tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(json_tmp, path.with_suffix(".json"))


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
    strict: bool = False,
    log=print,
) -> dict[str, Any]:
    """Load a checkpoint into ``model`` (and optionally ``optimizer``).

    ``strict=True`` is the resume path: every model tensor must be present
    with a matching shape, otherwise a ``ValueError`` lists what is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device, weights_only=False)

    model_state = checkpoint.get("model_state_dict", checkpoint)

    own = model.state_dict()
    model_state = remap_for_model(model, model_state)
    filtered_state = {
        key: value
        for key, value in model_state.items()
        if key in own and tuple(value.shape) == tuple(own[key].shape)
    }

    if strict:
        missing = sorted(set(own) - set(filtered_state))
        if missing:
            raise ValueError(
                f"checkpoint is missing {len(missing)} model tensors "
                f"(shape or key mismatch): {missing[:10]}"
            )

    n_params = sum(v.numel() for v in filtered_state.values())
    log(f"  checkpoint loaded {len(filtered_state)} tensors, {n_params:,} params")

    model.load_state_dict(filtered_state, strict=False)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except (RuntimeError, ValueError) as exc:
            log(f"Warning: Could not load optimizer state: {exc}")

    return {
        "epoch": checkpoint.get("epoch", 0),
        "loss": checkpoint.get("loss", float("inf")),
        "is_best": checkpoint.get("is_best", False),
        "best_cer": checkpoint.get("best_cer", checkpoint.get("loss", float("inf"))),
        "global_step": checkpoint.get("global_step", 0),
        "rng_state": checkpoint.get("rng_state"),
        "config": checkpoint.get("config", {}),
    }
