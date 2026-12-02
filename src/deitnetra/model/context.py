"""Bidirectional LSTM context smoother.

Netra applies a one-layer bidirectional LSTM between its merged encoder tokens
and the decoder. This module reproduces that shape (input ``width``,
hidden ``width // 2`` per direction, so the output is ``width``) and respects
padding by packing sequences, so padded positions never influence real ones.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BidirectionalContext(nn.Module):
    """One-layer bidirectional LSTM over a token sequence.

    Args:
        width: Input and output feature width. Must be even so each direction
            can use ``width // 2`` hidden units.
        layers: Number of LSTM layers.
        dropout: Dropout between layers (ignored when ``layers == 1``).
    """

    def __init__(self, width: int, layers: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        if width % 2:
            raise ValueError(f"BiLSTM width must be even, got {width}")
        self.width = width
        self.lstm = nn.LSTM(
            input_size=width,
            hidden_size=width // 2,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the BiLSTM.

        Args:
            x: ``(B, S, width)`` token sequence.
            padding_mask: ``(B, S)`` bool tensor, True marks padding.

        Returns:
            ``(B, S, width)``; padded positions are zero.
        """
        if padding_mask is None or not bool(padding_mask.any()):
            return self.lstm(x)[0]

        lengths = (~padding_mask.bool()).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(
            x.contiguous(),
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return out
