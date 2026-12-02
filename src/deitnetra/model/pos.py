"""Decomposed (factorized) 2-D positional embeddings.

Learned separable positional embedding for a 2-D token grid.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbed2D(nn.Module):
    """Learned separable positional embedding for a 2-D token grid.
    
    Args:
        d_model: Embedding width.
        max_h: Largest token-grid height the tables cover.
        max_w: Largest token-grid width the tables cover.
    """
    
    def __init__(self, d_model: int, max_h: int = 64, max_w: int = 2048) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_h = max_h
        self.max_w = max_w
        
        # (1, d, max_h) and (1, d, max_w) for interpolation
        self.table_h = nn.Parameter(torch.zeros(1, d_model, max_h))
        self.table_w = nn.Parameter(torch.zeros(1, d_model, max_w))
        nn.init.trunc_normal_(self.table_h, std=0.02)
        nn.init.trunc_normal_(self.table_w, std=0.02)
    
    def _resize(self, table: torch.Tensor, size: int) -> torch.Tensor:
        """Resize table to target size.
        
        Args:
            table: Input table.
            size: Target size.
            
        Returns:
            Resized table.
        """
        if size == table.shape[-1]:
            out = table
        else:
            out = F.interpolate(table, size=size, mode="linear", align_corners=False)
        return out.squeeze(0)  # (d, size)
    
    def forward(self, h_tokens: int, w_tokens: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return positional field of shape (h_tokens, w_tokens, d_model).
        
        Args:
            h_tokens: Number of tokens in height dimension.
            w_tokens: Number of tokens in width dimension.
            dtype: Data type for the output.
            
        Returns:
            Positional embedding field.
        """
        emb_h = self._resize(self.table_h, h_tokens)  # (d, h)
        emb_w = self._resize(self.table_w, w_tokens)  # (d, w)
        
        # Separable sum: pos[h, w, :] = emb_h[:, h] + emb_w[:, w]
        field = emb_h.t()[:, None, :] + emb_w.t()[None, :, :]  # (h, w, d)
        if dtype is not None:
            field = field.to(dtype)
        return field
    
    def forward_flat(self, h_tokens: int, w_tokens: int, dtype: torch.dtype | None = None,
                     **unused_context) -> torch.Tensor:
        """Return positional field flattened to (h*w, d), matching row-major tokens.
        
        Args:
            h_tokens: Number of tokens in height dimension.
            w_tokens: Number of tokens in width dimension.
            dtype: Data type for the output.
            **unused_context: Unused context parameters.
            
        Returns:
            Flattened positional embedding.
        """
        return self.forward(h_tokens, w_tokens, dtype=dtype).reshape(-1, self.d_model)