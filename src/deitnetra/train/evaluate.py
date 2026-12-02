"""Evaluation metrics for DeiTNetraOCR."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from ..model.model import DeiTNetraOCR


def evaluate_teacher_forced(
    model: DeiTNetraOCR,
    loader: DataLoader,
    tokenizer: Any,
    device: torch.device,
    use_bf16: bool = False,
) -> float:
    """Evaluate with teacher-forced decoding.
    
    Args:
        model: Model to evaluate.
        loader: DataLoader.
        tokenizer: Tokenizer.
        device: Device to use.
        use_bf16: Whether to use bfloat16.
        
    Returns:
        CER score.
    """
    model.eval()
    refs, hyps = [], []
    
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
                
            images = [im.to(device, non_blocking=True) for im in batch["images"]]
            labels = batch["labels"].to(device)
            lengths = batch["label_lengths"]
            
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(images, labels, lengths.to(device))
            
            pred_ids = logits.argmax(-1).cpu()
            
            for i in range(labels.shape[0]):
                n = int(lengths[i].item()) - 1  # Target positions (after <sos>)
                refs.append(tokenizer.decode(labels[i, 1 : 1 + n].tolist()))
                hyps.append(tokenizer.decode(pred_ids[i, :n].tolist()))
    
    # Compute CER
    cer = compute_cer(refs, hyps)
    return cer


def evaluate_greedy(
    model: DeiTNetraOCR,
    loader: DataLoader,
    tokenizer: Any,
    device: torch.device,
    use_bf16: bool = False,
    max_samples: int = 30,
) -> float:
    """Evaluate with greedy decoding.
    
    Args:
        model: Model to evaluate.
        loader: DataLoader.
        tokenizer: Tokenizer.
        device: Device to use.
        use_bf16: Whether to use bfloat16.
        max_samples: Maximum samples to evaluate.
        
    Returns:
        CER score.
    """
    model.eval()
    refs, hyps = [], []
    sample_count = 0
    
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
                
            if sample_count >= max_samples:
                break
                
            images = batch["images"]
            texts = batch.get("texts", [""] * len(images))
            
            # Limit samples
            batch_size = min(len(images), max_samples - sample_count)
            images = images[:batch_size]
            texts = texts[:batch_size]
            
            # Greedy decode each image
            for image, text in zip(images, texts):
                pred_ids = model.greedy_decode(image.to(device))
                pred_text = tokenizer.decode(pred_ids)
                
                refs.append(text)
                hyps.append(pred_text)
                sample_count += 1
            
            if sample_count >= max_samples:
                break
    
    # Compute CER
    cer = compute_cer(refs, hyps)
    return cer


def compute_cer(refs: list[str], hyps: list[str]) -> float:
    """Compute character error rate.
    
    Args:
        refs: Reference texts.
        hyps: Hypothesis texts.
        
    Returns:
        CER score.
    """
    if not refs:
        return 0.0
    
    total_edits = 0
    total_len = 0
    
    for ref, hyp in zip(refs, hyps):
        edits = edit_distance(ref, hyp)
        total_edits += edits
        total_len += len(ref)
    
    return total_edits / max(1, total_len)


def edit_distance(ref: str, hyp: str) -> int:
    """Compute Levenshtein edit distance.
    
    Args:
        ref: Reference string.
        hyp: Hypothesis string.
        
    Returns:
        Edit distance.
    """
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    
    # Single-row DP
    prev = list(range(len(ref) + 1))
    for j, hc in enumerate(hyp, start=1):
        cur = [j]
        for i, rc in enumerate(ref, start=1):
            cost = 0 if rc == hc else 1
            cur.append(min(prev[i] + 1, cur[i - 1] + 1, prev[i - 1] + cost))
        prev = cur
    return prev[-1]