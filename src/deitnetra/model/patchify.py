"""Patchification with adaptive width-only learned downsampling.

Converts line images to token sequences with optional width-axis merging.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def token_grid(height: int, width: int, patch_size: int = 8) -> tuple[int, int]:
    """Token grid (h_tokens, w_tokens) after patching, before downsampling.
    
    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        patch_size: Patch size for initial patchification.
        
    Returns:
        (h_tokens, w_tokens) token grid dimensions.
    """
    return math.ceil(height / patch_size), math.ceil(width / patch_size)


def pad_to_multiple(x: torch.Tensor, multiple: int) -> torch.Tensor:
    """Right/bottom pad tensor so dimensions are multiples of ``multiple``.
    
    Args:
        x: Input tensor.
        multiple: Multiple to pad to.
        
    Returns:
        Padded tensor.
    """
    if multiple <= 1:
        return x
    h, w = x.shape[-2], x.shape[-1]
    pad_h = (-h) % multiple
    pad_w = (-w) % multiple
    if pad_h == 0 and pad_w == 0:
        return x
    return F.pad(x, (0, pad_w, 0, pad_h), value=0.0)


def tokens_per_sample(height: int, width: int, patch_size: int, factor: float) -> int:
    """Number of tokens a sample yields at a given width-merge factor.
    
    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        patch_size: Patch size.
        factor: Width merge factor.
        
    Returns:
        Number of tokens.
    """
    h, w = token_grid(height, width, patch_size)
    return h * math.ceil(w / int(factor))


def choose_downsample_factor(
    height: int,
    width: int,
    patch_size: int = 8,
    max_tokens: int = 1024,
    max_factor: int = 8,
) -> float:
    """Smallest width factor in {1,2,4,8} that fits the token budget.
    
    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        patch_size: Patch size.
        max_tokens: Maximum tokens per line.
        max_factor: Maximum merge factor.
        
    Returns:
        Downsample factor.
    """
    factor = 1
    while factor <= max_factor:
        if tokens_per_sample(height, width, patch_size, factor) <= max_tokens:
            return float(factor)
        factor *= 2
    return float(max_factor)


class PatchTokenizer(nn.Module):
    """Pixel line -> token sequence, with optional learned width-axis merging.
    
    Args:
        in_channels: Number of input channels (1 for grayscale).
        d_model: Token embedding width (384).
        patch_size: Conv kernel/stride for initial patchification (8).
        max_tokens: Token budget per line.
        max_factor: Largest width merge factor (8 -> three stages).
        stem_layers: Number of stem layers (1 = single conv, 3 = conv stem).
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        d_model: int = 384,
        patch_size: int = 8,
        max_tokens: int = 1024,
        max_factor: int = 8,
        stem_layers: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.patch_size = patch_size
        self.max_tokens = max_tokens
        self.max_factor = max_factor
        self.truncated = 0  # Counter for truncated lines
        
        self.proj = nn.Conv2d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size
        ) if stem_layers <= 1 else self._build_stem(in_channels, d_model, patch_size)
        
        # Width-only merge stages
        n_stages = int(math.log2(max_factor))
        self.merge_stages = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(d_model, d_model, kernel_size=(1, 2), stride=(1, 2), bias=False),
                nn.GroupNorm(1, d_model),
                nn.GELU(),
            )
            for _ in range(n_stages)
        ])
        
        self._init_box_filters()
    
    def _build_stem(self, in_channels: int, d_model: int, patch_size: int) -> nn.Module:
        """Three stride-2 convolutions: same 8x token grid, learned local features.
        
        Args:
            in_channels: Number of input channels.
            d_model: Model dimension.
            patch_size: Patch size (must be divisible by 4).
            
        Returns:
            Stem module.
        """
        if patch_size % 4:
            raise ValueError(f"conv stem needs a patch size divisible by 4, got {patch_size}")
        s0 = patch_size // 4
        c1, c2 = d_model // 4, d_model // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, stride=s0, padding=1),
            nn.GroupNorm(1, c1), nn.GELU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            nn.GroupNorm(1, c2), nn.GELU(),
            nn.Conv2d(c2, d_model, 3, stride=2, padding=1),
            nn.GroupNorm(1, d_model), nn.GELU(),
        )
    
    def _init_box_filters(self) -> None:
        """Initialize each merge conv as a per-channel 2-pixel average."""
        for stage in self.merge_stages:
            conv = stage[0]
            with torch.no_grad():
                conv.weight.zero_()
                for c in range(self.d_model):
                    conv.weight[c, c, 0, :] = 0.5
    
    def forward(self, x: torch.Tensor, factor: float | None = None) -> torch.Tensor:
        """Patchify and merge.
        
        Args:
            x: (B, C, H, W) normalized grayscale.
            factor: 1, 2, 4 or 8. If None, computes per-sample adaptive factors.
            
        Returns:
            (B, T, d_model) tokens.
        """
        tokens, _, _ = self.forward_with_grid(x, factor=factor)
        return tokens
    
    def forward_with_grid(
        self, x: torch.Tensor, factor: float | None = None
    ) -> tuple[torch.Tensor, int, int]:
        """Patchify and merge, also returning the actual (h_tok, w_tok) grid.
        
        Args:
            x: (B, C, H, W) normalized grayscale.
            factor: 1, 2, 4 or 8. If None, computes per-sample adaptive factors.
            
        Returns:
            (tokens, h_tok, w_tok) tuple.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() != 4:
            raise ValueError(f"expected (C,H,W) or (B,C,H,W), got {tuple(x.shape)}")
        
        if factor is None:
            _, _, h_px, w_px = x.shape
            factor = choose_downsample_factor(
                h_px, w_px, self.patch_size, self.max_tokens, self.max_factor
            )
        
        x = pad_to_multiple(x, self.patch_size)
        feats = self.proj(x)  # (B, d, h, w)
        feats = self._apply_merge(feats, factor)
        _, _, h_tok, w_tok = feats.shape
        tokens = feats.flatten(2).transpose(1, 2)  # (B, h*w, d)
        if tokens.shape[1] > self.max_tokens:
            self.truncated += 1
            tokens = tokens[:, : self.max_tokens]
        return tokens, h_tok, w_tok
    
    def _apply_merge(self, feats: torch.Tensor, factor: float) -> torch.Tensor:
        """Apply width-only merge stages.
        
        Args:
            feats: Feature tensor.
            factor: Merge factor.
            
        Returns:
            Merged features.
        """
        n_stages = 0
        f = factor
        while f >= 2 and n_stages < len(self.merge_stages):
            f /= 2
            n_stages += 1
        for i in range(n_stages):
            if feats.shape[-1] % 2:
                feats = F.pad(feats, (0, 1, 0, 0), value=0.0)
            feats = self.merge_stages[i](feats)
        return feats