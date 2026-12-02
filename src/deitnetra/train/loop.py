"""Training loop utilities."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from ..data.collate import collate_fn
from ..model.model import DeiTNetraOCR
from .loss import combined_loss


def train_one_step(
    model: DeiTNetraOCR,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_bf16: bool = False,
    kd_weight: float = 0.0,
    kd_temp: float = 2.0,
    eos_weight: float = 1.0,
    teacher: Any = None,
    grad_clip_norm: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Train for one step.
    
    Args:
        model: Model to train.
        batch: Batch data.
        optimizer: Optimizer.
        device: Device to use.
        use_bf16: Whether to use bfloat16.
        kd_weight: Knowledge distillation weight.
        kd_temp: Knowledge distillation temperature.
        eos_weight: EOS token weight.
        teacher: Teacher model for KD.
        grad_clip_norm: Global-norm clip value for gradients.
        
    Returns:
        (loss, n_targets) tuple.
    """
    model.train()
    
    # Move batch to device
    images = [im.to(device, non_blocking=True) for im in batch["images"]]
    labels = batch["labels"].to(device)
    lengths = batch["label_lengths"].to(device)
    
    # Get teacher data if available
    teacher_data = None
    if teacher is not None and kd_weight > 0.0:
        paths = batch.get("paths", [])
        if paths:
            teacher_data = teacher.lookup(paths, labels.shape[1] - 1, device)
    
    # Forward pass
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(images, labels, lengths)
    
    # Compute loss
    if teacher_data is not None:
        teacher_idx, teacher_logits, teacher_valid = teacher_data
        loss, ce_loss, n_targets = combined_loss(
            logits,
            labels[:, 1:],  # Target is shifted
            pad_id=model.config.pad_id,
            eos_weight=eos_weight,
            teacher_idx=teacher_idx,
            teacher_logits=teacher_logits,
            teacher_valid=teacher_valid,
            kd_weight=kd_weight,
            kd_temp=kd_temp,
        )
    else:
        loss, ce_loss, n_targets = combined_loss(
            logits,
            labels[:, 1:],  # Target is shifted
            pad_id=model.config.pad_id,
            eos_weight=eos_weight,
            kd_weight=0.0,  # No KD
        )
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    
    return loss, n_targets


def train_one_epoch(
    model: DeiTNetraOCR,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_bf16: bool = False,
    kd_weight: float = 0.0,
    kd_temp: float = 2.0,
    eos_weight: float = 1.0,
    teacher: Any = None,
    log_every: int = 100,
    max_steps: int = 0,
    grad_clip_norm: float = 1.0,
) -> tuple[float, int]:
    """Train for one epoch.
    
    Args:
        model: Model to train.
        loader: DataLoader.
        optimizer: Optimizer.
        device: Device to use.
        use_bf16: Whether to use bfloat16.
        kd_weight: Knowledge distillation weight.
        kd_temp: Knowledge distillation temperature.
        eos_weight: EOS token weight.
        teacher: Teacher model for KD.
        log_every: Log frequency.
        max_steps: Maximum steps to run (0 = all).
        grad_clip_norm: Global-norm clip value for gradients.
        
    Returns:
        (mean_loss, total_targets) tuple.
    """
    total_loss = 0.0
    total_targets = 0
    step_count = 0
    
    for step, batch in enumerate(loader):
        if max_steps > 0 and step >= max_steps:
            break
            
        if batch is None:
            continue
            
        loss, n_targets = train_one_step(
            model,
            batch,
            optimizer,
            device,
            use_bf16,
            kd_weight,
            kd_temp,
            eos_weight,
            teacher,
            grad_clip_norm,
        )
        
        total_loss += loss.item() * n_targets
        total_targets += n_targets
        step_count += 1
        
        if log_every and (step + 1) % log_every == 0:
            print(f"  Step {step + 1}: loss={loss.item():.4f}")
    
    mean_loss = total_loss / max(1, total_targets)
    return mean_loss, total_targets