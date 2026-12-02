"""Batching utilities for token-budget training."""

from __future__ import annotations

import functools
from pathlib import Path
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


def _image_size(path: str) -> tuple[int, int]:
    """Read one image's (height, width), falling back to a nominal line size."""
    from PIL import Image

    try:
        with Image.open(path) as img:
            return img.height, img.width
    except Exception:
        return 48, 256


def read_sizes_cached(
    samples: list[Any],
    cache_path: str | Path,
    threads: int = 8,
) -> list[tuple[int, int]]:
    """Return per-sample image sizes, caching them beside the manifest.

    Opening 1.24M images costs about an hour on a cold Windows volume, and the
    trainer re-reads every manifest on each start, so the result is persisted as
    ``path<TAB>height<TAB>width`` lines. Only paths missing from the cache are
    opened, and those reads run on a small thread pool (the cost is file-system
    latency, not CPU).

    Args:
        samples: Manifest samples with an ``image_path`` attribute.
        cache_path: Cache file to read and extend.
        threads: Parallel readers used for cache misses.

    Returns:
        One ``(height, width)`` pair per sample, in input order.
    """
    from concurrent.futures import ThreadPoolExecutor

    cached: dict[str, tuple[int, int]] = {}
    cache = Path(cache_path)
    if cache.exists():
        with cache.open("r", encoding="utf-8", newline="") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 3:
                    try:
                        cached[parts[0]] = (int(parts[1]), int(parts[2]))
                    except ValueError:
                        continue

    paths = [str(sample.image_path) for sample in samples]
    missing = [path for path in paths if path not in cached]
    if missing:
        # Chunk the work: ``ThreadPoolExecutor.map`` with one future per image
        # would queue 1.24M futures and choke on its own bookkeeping.
        chunk_size = 1024
        chunks = [
            missing[start : start + chunk_size]
            for start in range(0, len(missing), chunk_size)
        ]
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for chunk, sizes_chunk in zip(
                chunks, pool.map(lambda chunk: [_image_size(p) for p in chunk], chunks)
            ):
                cached.update(zip(chunk, sizes_chunk))
        cache.parent.mkdir(parents=True, exist_ok=True)
        temp = cache.with_suffix(cache.suffix + ".tmp")
        with temp.open("w", encoding="utf-8", newline="") as handle:
            for path, (height, width) in cached.items():
                handle.write(f"{path}\t{height}\t{width}\n")
        temp.replace(cache)

    return [cached[path] for path in paths]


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
    attention_cap: int = 2 ** 27,
    sizes: list[tuple[int, int]] | None = None,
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
        attention_cap: Max B*heads*T^2 attention elements per sub-batch.
        sizes: Pre-resolved (height, width) per sample; read from disk when None.
        
    Returns:
        DataLoader instance.
    """
    from .dataset import LineDataset
    from .collate import TokenBudgetBatchSampler, collate_fn
    
    if sizes is None:
        sizes = [_image_size(str(sample.image_path)) for sample in samples]
    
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
        attention_cap,
        nhead,
    )
    
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=functools.partial(collate_fn, tokenizer=tokenizer, max_len=max_len),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    
    return loader