"""Compatibility wrapper for the Netra cluster tokenizer.

``SimpleTokenizer`` is the historical import name; it now resolves to
``ClusterTokenizer`` so train/evaluate/precompute share one implementation and
the character fallback when no vocabulary file is available.
"""

from __future__ import annotations

from ..text.tokenizer import ClusterTokenizer

SimpleTokenizer = ClusterTokenizer

__all__ = ["ClusterTokenizer", "SimpleTokenizer"]
