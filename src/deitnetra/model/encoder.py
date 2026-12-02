"""Native-resolution transformer encoder.

Pre-LN transformer encoder for processing whole line images without chunking.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class NativeResEncoder(nn.Module):
    """Stack of pre-LN transformer encoder layers.
    
    Args:
        d_model: Model width (384).
        nhead: Number of attention heads (8).
        num_layers: Number of layers (6).
        dim_feedforward: FFN width (1024).
        dropout: Dropout probability.
        activation: Activation function ("gelu" or "relu").
        norm_first: Whether to use pre-LN (True) or post-LN (False).
    """
    
    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model {d_model} must be divisible by nhead {nhead}")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.num_layers = num_layers
        
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=norm_first,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode tokens.
        
        Args:
            tokens: (B, T, d_model) input tokens.
            key_padding_mask: (B, T) bool mask, True marks padding to ignore.
            
        Returns:
            (B, T, d_model) context-aware tokens.
        """
        out = self.layers(tokens, src_key_padding_mask=key_padding_mask)
        return self.final_norm(out)