"""Read-only training diagnostics: encoder health and decoder attention.

Neither entry point may ever raise into the training loop; failures are
returned as ``{"error": "..."}`` so the epoch can continue.
"""

from __future__ import annotations

from .attention import capture_attention
from .encoder import encoder_stats

__all__ = ["capture_attention", "encoder_stats"]
