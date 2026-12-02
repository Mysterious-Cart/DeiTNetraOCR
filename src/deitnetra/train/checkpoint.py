"""Checkpointing utilities for DeiTNetraOCR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ..config import Config
from ..model.layerscale import remap_for_model


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    config: Config,
    epoch: int,
    loss: float,
    optimizer: torch.optim.Optimizer | None = None,
    is_best: bool = False,
) -> None:
    """Save a training checkpoint.
    
    Args:
        path: Path to save checkpoint.
        model: Model to save.
        config: Configuration.
        epoch: Current epoch.
        loss: Current loss/metric.
        optimizer: Optimizer state.
        is_best: Whether this is the best checkpoint.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Handle torch.compile wrapper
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
    }
    
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    
    torch.save(checkpoint, path)
    
    # Also save a JSON summary with metadata
    summary = {
        "epoch": epoch,
        "loss": loss,
        "is_best": is_best,
        "path": str(path),
    }
    
    summary_path = path.with_suffix(".json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load a training checkpoint.
    
    Args:
        path: Path to checkpoint.
        model: Model to load state into.
        optimizer: Optimizer to load state into.
        device: Device to load on.
        
    Returns:
        Checkpoint metadata.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        # Older torch versions do not accept weights_only.
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    
    # Load model state
    model_state = checkpoint.get("model_state_dict", checkpoint)
    
    # Fix for LayerScale warm-start seeding bug
    own = model.state_dict()
    own_legacy = dict(own)
    for _k, _v in own.items():
        if ".layer." in _k:
            own_legacy.setdefault(_k.replace(".layer.", "."), _v)
    
    # Remap keys if needed
    model_state = remap_for_model(model, model_state)
    
    # Filter to only matching keys
    filtered_state = {}
    for key, value in model_state.items():
        if key in own and tuple(value.shape) == tuple(own[key].shape):
            filtered_state[key] = value
    
    # Log seeding statistics
    n_params = sum(v.numel() for v in filtered_state.values())
    print(f"  checkpoint seeded {len(filtered_state)} tensors, {n_params:,} params")
    
    try:
        model.load_state_dict(filtered_state, strict=False)
    except RuntimeError as e:
        # Try loading with _orig_mod prefix (torch.compile)
        if "model" in checkpoint:
            model.load_state_dict(filtered_state, strict=False)
        else:
            raise e
    
    # Load optimizer state if available
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except RuntimeError:
            print("Warning: Could not load optimizer state")
    
    return {
        "epoch": checkpoint.get("epoch", 0),
        "loss": checkpoint.get("loss", float("inf")),
        "is_best": checkpoint.get("is_best", False),
        "config": checkpoint.get("config", {}),
    }