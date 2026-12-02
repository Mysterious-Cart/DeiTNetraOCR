"""Collation functions for variable-length sequences."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from ..model.patchify import choose_downsample_factor, tokens_per_sample


class TokenBudgetBatchSampler:
    """Batch sampler that respects a token budget.
    
    Args:
        sizes: List of (height, width) tuples for each sample.
        batch_tokens: Maximum tokens per batch.
        patch_size: Patch size for token calculation.
        max_tokens: Maximum tokens per line.
        max_images: Maximum images per batch.
        shuffle: Whether to shuffle samples.
        seed: Random seed.
        max_factor: Largest width merge factor for token accounting.
    """
    
    def __init__(
        self,
        sizes: list[tuple[int, int]],
        batch_tokens: int,
        patch_size: int = 8,
        max_tokens: int = 2048,
        max_images: int = 64,
        shuffle: bool = True,
        seed: int = 42,
        max_factor: int = 8,
    ) -> None:
        self.sizes = sizes
        self.batch_tokens = batch_tokens
        self.patch_size = patch_size
        self.max_tokens = max_tokens
        self.max_images = max_images
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.max_factor = max_factor
        
        # Precompute token counts
        self.token_counts = []
        for h, w in sizes:
            factor = choose_downsample_factor(h, w, patch_size, max_tokens, self.max_factor)
            tokens = min(tokens_per_sample(h, w, patch_size, factor), max_tokens)
            self.token_counts.append(tokens)
    
    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for reproducible shuffling."""
        self.epoch = epoch
    
    def _batches(self):
        """Private generator yielding batches for the current epoch."""
        import random
        
        indices = list(range(len(self.sizes)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(indices)
        
        batch = []
        batch_tokens = 0
        
        for idx in indices:
            tokens = self.token_counts[idx]
            
            # Check if adding this sample would exceed budgets
            if (batch and (
                batch_tokens + tokens > self.batch_tokens or
                len(batch) >= self.max_images
            )):
                yield batch
                batch = []
                batch_tokens = 0
            
            batch.append(idx)
            batch_tokens += tokens
        
        if batch:
            yield batch
    
    def __len__(self) -> int:
        """Return the exact number of batches."""
        return sum(1 for _ in self._batches())
    
    def __iter__(self):
        """Generate batches."""
        return iter(self._batches())


def collate_fn(batch: list, tokenizer, max_len: int = 512) -> dict[str, Any] | None:
    """Collate function for variable-length sequences.
    
    Args:
        batch: List of (image, text, path) tuples.
        tokenizer: Tokenizer instance.
        max_len: Maximum sequence length.
        
    Returns:
        Collated batch or None if empty.
    """
    if not batch:
        return None
    
    images = [item[0] for item in batch]
    paths = [item[2] for item in batch]
    
    # Encode and pad text
    ids: list[torch.Tensor] = []
    n_trunc = 0
    for _, text, _ in batch:
        t = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        if t.numel() > max_len:
            t = torch.cat([t[: max_len - 1], torch.tensor([tokenizer.eos_idx])])
            n_trunc += 1
        ids.append(t)
    
    lengths = torch.tensor([t.numel() for t in ids], dtype=torch.long)
    labels = torch.full((len(ids), int(lengths.max())), tokenizer.pad_idx, dtype=torch.long)
    for i, t in enumerate(ids):
        labels[i, : t.numel()] = t
    
    return {
        "images": images,
        "labels": labels,
        "label_lengths": lengths,
        "paths": paths,
        "texts": [item[1] for item in batch],
        "n_text_trunc": n_trunc,
    }