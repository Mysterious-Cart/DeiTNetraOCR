"""Learning rate schedules for training."""

from __future__ import annotations

import math


def cosine_schedule(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int = 0,
) -> float:
    """Cosine learning rate schedule with linear warmup.
    
    Args:
        epoch: Current epoch (0-indexed).
        total_epochs: Total number of epochs.
        base_lr: Peak learning rate after warmup.
        min_lr: Minimum learning rate at the end.
        warmup_epochs: Number of warmup epochs.
        
    Returns:
        Learning rate for the current epoch.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        # Linear warmup
        return base_lr * (epoch + 1) / warmup_epochs
    
    # Cosine decay
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def linear_schedule(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int = 0,
) -> float:
    """Linear learning rate schedule with linear warmup.
    
    Args:
        epoch: Current epoch (0-indexed).
        total_epochs: Total number of epochs.
        base_lr: Peak learning rate after warmup.
        min_lr: Minimum learning rate at the end.
        warmup_epochs: Number of warmup epochs.
        
    Returns:
        Learning rate for the current epoch.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        # Linear warmup
        return base_lr * (epoch + 1) / warmup_epochs
    
    # Linear decay
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)))
    return base_lr - (base_lr - min_lr) * progress


def constant_schedule(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int = 0,
) -> float:
    """Constant learning rate schedule with linear warmup.
    
    Args:
        epoch: Current epoch (0-indexed).
        total_epochs: Total number of epochs.
        base_lr: Peak learning rate after warmup.
        min_lr: Minimum learning rate at the end (ignored).
        warmup_epochs: Number of warmup epochs.
        
    Returns:
        Learning rate for the current epoch.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        # Linear warmup
        return base_lr * (epoch + 1) / warmup_epochs
    
    # Constant after warmup
    return base_lr


def get_lr_schedule(schedule_name: str):
    """Get a learning rate schedule function by name.
    
    Args:
        schedule_name: Name of the schedule ("cosine", "linear", "constant").
        
    Returns:
        Schedule function.
    """
    schedules = {
        "cosine": cosine_schedule,
        "linear": linear_schedule,
        "constant": constant_schedule,
    }
    
    if schedule_name not in schedules:
        raise ValueError(f"Unknown schedule: {schedule_name}")
    
    return schedules[schedule_name]