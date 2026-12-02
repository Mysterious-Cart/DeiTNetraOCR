"""Dataset wrapper for line OCR."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset

from .manifest import LineSample
from .preprocess import preprocess_image


class LineDataset(Dataset):
    """Dataset for line OCR.
    
    Args:
        samples: List of line samples.
        mean: Normalization mean.
        std: Normalization std.
    """
    
    def __init__(
        self,
        samples: list[LineSample],
        mean: float = 0.5,
        std: float = 0.5,
    ) -> None:
        self.samples = samples
        self.mean = mean
        self.std = std
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, str]:
        """Get a sample.
        
        Args:
            idx: Sample index.
            
        Returns:
            (image_tensor, text, image_path) tuple.
        """
        sample = self.samples[idx]
        with Image.open(sample.image_path) as img:
            image = preprocess_image(img, mean=self.mean, std=self.std)
        return image, sample.text, str(sample.image_path)