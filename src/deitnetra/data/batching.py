"""Batching utilities for token-budget training."""

from __future__ import annotations

from typing import Any

from torch.utils.data import DataLoader

from ..model.patchify import choose_downsample_factor, tokens_per_sample


class AttentionCappedBatches:
    """Split batches whose B x heads x T^2 attention area exceeds a cap.
    
    Args:
        inner: Inner batch sampler.
        tokens: Per-sample token counts.
        cap_elements: Maximum attention elements.
        heads: Number of attention heads.
    """
    
    def __init__(
        self,
        inner: Any,
        tokens: list[int],
        cap_elements: int,
        heads: int,
    ) -> None:
        self.inner = inner
        self.tokens = tokens
        self.cap = cap_elements
        self.heads = heads
    
    def set_epoch(self, epoch: int) -> None:
        """Set the epoch."""
        self.inner.set_epoch(epoch)
    
    def __len__(self) -> int:
        # Count actual (possibly split) sub-batches, consistent with __iter__
        return sum(1 for _ in self)
    
    def __iter__(self):
        """Iterate over batches, splitting if necessary."""
        for batch in self.inner:
            t_max = max(self.tokens[i] for i in batch)
            max_b = max(1, self.cap // (self.heads * t_max * t_max))
            for k in range(0, len(batch), max_b):
                yield batch[k : k + max_b]


def build_dataloader(
    samples: list[Any],
    batch_tokens: int,
    max_images: int,
    patch_size: int,
    max_tokens: int,
    tokenizer,
    max_len: int,
    num_workers: int = 4,
    shuffle: bool = True,
    seed: int = 42,
    mean: float = 0.5,
    std: float = 0.5,
    max_factor: int = 8,
    nhead: int = 8,
) -> DataLoader:
    """Build a DataLoader with token-budget batching.
    
    Args:
        samples: List of line samples.
        batch_tokens: Maximum tokens per batch.
        max_images: Maximum images per batch.
        patch_size: Patch size.
        max_tokens: Maximum tokens per line.
        tokenizer: Tokenizer instance.
        max_len: Maximum sequence length.
        num_workers: Number of workers.
        shuffle: Whether to shuffle.
        seed: Random seed.
        mean: Normalization mean.
        std: Normalization std.
        max_factor: Largest width merge factor for token accounting.
        nhead: Attention heads, used for the attention-cap batch size.
        
    Returns:
        DataLoader instance.
    """
    from .dataset import LineDataset
    from .collate import TokenBudgetBatchSampler, collate_fn
    
    # Get image sizes for token calculation
    sizes = []
    from PIL import Image
    
    for sample in samples:
        try:
            with Image.open(sample.image_path) as img:
                sizes.append((img.height, img.width))
        except Exception:
            # Use default size if image can't be loaded
            sizes.append((48, 256))
    
    dataset = LineDataset(samples, mean=mean, std=std)
    sampler = TokenBudgetBatchSampler(
        sizes,
        batch_tokens=batch_tokens,
        patch_size=patch_size,
        max_tokens=max_tokens,
        max_images=max_images,
        shuffle=shuffle,
        seed=seed,
        max_factor=max_factor,
    )
    
    # Wrap with attention capping
    batch_sampler = AttentionCappedBatches(
        sampler, 
        [tokens_per_sample(h, w, patch_size, choose_downsample_factor(h, w, patch_size, max_tokens, max_factor)) for h, w in sizes],
        2 ** 27,  # Default attention cap
        nhead,
    )
    
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=lambda batch: collate_fn(batch, tokenizer, max_len),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    
    return loader