"""Image preprocessing for DeiTNetraOCR."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def to_grayscale(image: Image.Image) -> Image.Image:
    """Convert to single-channel luminance (L)."""
    if image.mode == "L":
        return image
    return image.convert("L")


def normalize(array: np.ndarray, mean: float = 0.5, std: float = 0.5) -> np.ndarray:
    """Map [0, 1] float array to [(0-mean)/std, (1-mean)/std]."""
    return (array.astype(np.float32) - mean) / std


def preprocess_image(image: Image.Image, mean: float = 0.5, std: float = 0.5) -> torch.Tensor:
    """PIL image -> float tensor of shape (1, H, W) at native resolution.
    
    Args:
        image: PIL image.
        mean: Normalization mean.
        std: Normalization std.
        
    Returns:
        Preprocessed tensor.
    """
    gray = to_grayscale(image)
    array = np.asarray(gray, dtype=np.float32) / 255.0
    array = normalize(array, mean=mean, std=std)
    return torch.from_numpy(array).unsqueeze(0)  # (1, H, W)