"""Multi-head attention with QK-norm.

Drop-in multi-head attention with per-head LayerNorm on q and k.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QKNormMHA(nn.Module):
    """Drop-in multi-head attention with per-head LayerNorm on q and k.
    
    Args:
        embed_dim: Model width (384).
        num_heads: Number of heads (8).
        dropout: Attention dropout.
        normalize: Apply the q/k norms.
        bias: Keep the input projection bias.
    """
    
    def __init__(
        self,
        embed_dim: int = 384,
        num_heads: int = 8,
        dropout: float = 0.0,
        normalize: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} not divisible by num_heads {num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.normalize = normalize
        self.batch_first = False
        
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * embed_dim)) if bias else None
        nn.init.xavier_uniform_(self.in_proj_weight)
        
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
    
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(T, B, E) -> (B, H, T, hd)."""
        t, b, _ = x.shape
        return x.reshape(t, b * self.num_heads, self.head_dim).transpose(0, 1).reshape(
            b, self.num_heads, t, self.head_dim
        )
    
    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, H, T, hd) -> (T, B, E), matching PyTorch's reshape chain."""
        b, h, t, hd = x.shape
        x = x.reshape(b * h, t, hd).transpose(0, 1)      # (T, B*H, hd)
        return x.reshape(t, b, h * hd)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, None]:
        """Forward pass.
        
        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            key_padding_mask: Key padding mask.
            need_weights: Whether to return attention weights.
            average_attn_weights: Whether to average attention weights.
            is_causal: Whether to use causal masking.
            
        Returns:
            (output, None) tuple.
        """
        e = self.embed_dim
        w, b = self.in_proj_weight, self.in_proj_bias
        
        if query is key and key is value:                     # self-attention
            qkv = F.linear(query, w, b)
            q, k, v = qkv.chunk(3, dim=-1)
        else:                                                 # cross-attention
            q = F.linear(query, w[:e], None if b is None else b[:e])
            kv = F.linear(key, w[e:], None if b is None else b[e:])
            k, v = kv.chunk(2, dim=-1)
        
        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)
        
        if self.normalize:
            q = self.q_norm(q)
            k = self.k_norm(k)
        
        bsz, heads, tgt_len, _ = q.shape
        src_len = k.shape[2]
        
        causal = bool(is_causal)
        float_mask = None
        if attn_mask is not None:
            if self._is_standard_causal(attn_mask):
                causal = True
            else:
                float_mask = attn_mask
                if float_mask.dim() == 2:
                    float_mask = float_mask.unsqueeze(0).unsqueeze(0)
                if not float_mask.is_floating_point():
                    float_mask = torch.zeros_like(
                        float_mask, dtype=q.dtype).masked_fill(float_mask, float("-inf"))
        
        keep = None
        if key_padding_mask is not None:
            keep = (~key_padding_mask.bool())[:, None, None, :]     # (B,1,1,S) True=keep
        
        bias = None
        use_causal = False
        if keep is None and float_mask is None:
            use_causal = causal
        elif keep is not None and float_mask is None:
            bias = keep.expand(bsz, 1, tgt_len, src_len)
            if causal:
                bias = bias & torch.ones(
                    tgt_len, src_len, dtype=torch.bool, device=q.device).tril()
        else:
            bias = float_mask if float_mask is not None else None
            if keep is not None:
                pad_term = torch.zeros((), dtype=q.dtype, device=q.device).masked_fill(
                    ~keep, torch.finfo(q.dtype).min)
                bias = pad_term if bias is None else bias + pad_term
            if causal:
                bias = bias + torch.zeros(1, 1, tgt_len, src_len, dtype=q.dtype,
                                          device=q.device).masked_fill(
                    torch.ones(tgt_len, src_len, dtype=torch.bool, device=q.device).triu(1),
                    float("-inf"))
        
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=use_causal,
        )
        return self.out_proj(self._merge_heads(out)), None
    
    @staticmethod
    def _is_standard_causal(mask: torch.Tensor) -> bool:
        """True if `mask` is the usual lower-triangular keep / upper-triangular -inf mask."""
        if mask.dim() != 2 or mask.shape[0] != mask.shape[1]:
            return False
        t = mask.shape[0]
        tri = torch.ones(t, t, dtype=torch.bool, device=mask.device).tril()
        if mask.dtype == torch.bool:
            return bool(torch.equal(mask, ~tri))
        if not mask.is_floating_point():
            return False
        low = mask.masked_select(tri)
        high = mask.masked_select(~tri)
        return bool((low == 0).all()) and bool((high < -1e30).all())