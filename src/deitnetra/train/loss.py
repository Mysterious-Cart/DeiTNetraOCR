"""Loss functions for DeiTNetraOCR training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int = 0,
    eos_weight: float = 1.0,
    eos_id: int = 3,
) -> torch.Tensor:
    """Cross-entropy loss with optional EOS weighting.
    
    Args:
        logits: (B, T, vocab) model outputs.
        targets: (B, T) target tokens.
        pad_id: Padding token ID.
        eos_weight: Weight for EOS token.
        eos_id: End-of-sequence token ID.
        
    Returns:
        Scalar loss.
    """
    # Flatten
    logits_flat = logits.reshape(-1, logits.shape[-1])
    targets_flat = targets.reshape(-1)
    
    # Create mask
    mask = targets_flat != pad_id
    
    # Apply EOS weighting if needed
    if eos_weight != 1.0:
        weight = torch.where(
            targets_flat == eos_id,  # EOS token
            torch.full_like(targets_flat, eos_weight, dtype=torch.float),
            torch.ones_like(targets_flat, dtype=torch.float),
        )
        weight = weight * mask.float()
    else:
        weight = mask.float()
    
    # Compute loss
    loss = F.cross_entropy(logits_flat, targets_flat, reduction="none")
    loss = (loss * weight).sum() / weight.sum().clamp(min=1.0)
    
    return loss


def kd_loss(
    student_logits: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_valid: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Knowledge distillation loss with sparse top-K teacher logits.
    
    Args:
        student_logits: (B, T, vocab) student outputs.
        teacher_idx: (B, T, K) teacher top-K indices.
        teacher_logits: (B, T, K) teacher top-K logits.
        teacher_valid: (B, T) mask for valid teacher positions.
        temperature: Softmax temperature.
        
    Returns:
        Scalar KL loss.
    """
    # Gather student logits at teacher positions
    student_logits_k = student_logits.gather(-1, teacher_idx)  # (B, T, K)
    
    # Apply temperature and softmax
    p_student = F.softmax(student_logits_k / temperature, dim=-1)
    p_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    
    # Compute KL divergence
    kl = (p_teacher * (p_teacher.clamp_min(1e-8).log() - p_student.clamp_min(1e-8).log())).sum(-1)
    
    # Apply mask
    mask = teacher_valid.to(kl.dtype)
    loss = (kl * mask).sum() / mask.sum().clamp(min=1.0)
    
    # Scale by temperature^2 as in standard KD
    loss = loss * (temperature ** 2)
    
    return loss


def combined_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int = 0,
    eos_weight: float = 1.0,
    eos_id: int = 3,
    teacher_idx: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
    teacher_valid: torch.Tensor | None = None,
    kd_weight: float = 0.0,
    kd_temp: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Combined cross-entropy and knowledge distillation loss.
    
    Args:
        logits: (B, T, vocab) student outputs.
        targets: (B, T) target tokens.
        pad_id: Padding token ID.
        eos_weight: Weight for EOS token.
        eos_id: End-of-sequence token ID.
        teacher_idx: (B, T, K) teacher top-K indices.
        teacher_logits: (B, T, K) teacher top-K logits.
        teacher_valid: (B, T) mask for valid teacher positions.
        kd_weight: Weight for KD loss.
        kd_temp: Temperature for KD.
        
    Returns:
        (total_loss, ce_loss, n_targets) tuple.
    """
    # Cross-entropy loss
    ce_loss = cross_entropy_loss(logits, targets, pad_id, eos_weight, eos_id)
    
    # Count targets (for reporting)
    mask = targets != pad_id
    n_targets = mask.sum().item()
    
    # KD loss if available
    kd_loss_val = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
    if kd_weight > 0.0 and teacher_idx is not None and teacher_logits is not None and teacher_valid is not None:
        kd_loss_val = kd_loss(logits, teacher_idx, teacher_logits, teacher_valid, kd_temp)
    
    # Combine losses
    total_loss = ce_loss + kd_weight * kd_loss_val
    
    return total_loss, ce_loss, n_targets