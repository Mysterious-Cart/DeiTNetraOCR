"""Netra-compatible Khmer cluster tokenizer.

Encodes Khmer as Khmer Character Clusters (KCC) and Latin/digits/other
per character. Out-of-vocabulary clusters decompose to their codepoints.
Decode optionally applies Netra's ``clean_text`` cleanup.
"""

from __future__ import annotations

import json
from pathlib import Path

from .postprocess import clean_text
from .segmenters import MultiScriptSegmenter

# Built-in fallback when no vocabulary file is available: specials plus the
# Khmer code points the old character tokenizer supported.
_FALLBACK_KHMER = (
    "កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវឝឞសហឡអឣឤឥឦឧឨឩឪឫឬឭឮឯឰឱឲឳ"
    "឴឵ាិីឹឺុូួើឿៀេែៃោៅំះៈ៉៊់៌៍៎៏័៑្៓។៕៖ៗ៘៙៚ៜ៝៞៟០១២៣៤៥៦៧៨៩"
)


class ClusterTokenizer:
    """Tokenizer using grapheme-cluster segmentation.

    Args:
        vocab_path: JSON ``{token: id}`` file. When absent or missing, a
            built-in Khmer character fallback is used.
        segmenter: Optional ``MultiScriptSegmenter`` override.
    """

    def __init__(
        self,
        vocab_path: str | Path | None = None,
        segmenter: MultiScriptSegmenter | None = None,
    ) -> None:
        self.segmenter = segmenter if segmenter is not None else MultiScriptSegmenter()

        path = Path(vocab_path) if vocab_path is not None else None
        if path is not None and path.exists():
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.char2idx = {str(token): int(idx) for token, idx in loaded.items()}
        else:
            self.char2idx = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
            for i, char in enumerate(_FALLBACK_KHMER, start=4):
                self.char2idx[char] = i

        self.idx2char = {v: k for k, v in self.char2idx.items()}
        self.vocab_size = len(self.char2idx)

        self.sos_idx = self.char2idx.get("<sos>", 2)
        self.eos_idx = self.char2idx.get("<eos>", 3)
        self.pad_idx = self.char2idx.get("<pad>", 0)
        self.unk_idx = self.char2idx.get("<unk>", 1)

    def encode(self, text: str) -> list[int]:
        """Encode text to token ids (sos ... eos)."""
        ids = [self.sos_idx]
        for piece in self.segmenter.segment(text):
            ids.extend(self._encode_piece(piece))
        ids.append(self.eos_idx)
        return ids

    def _encode_piece(self, piece: str) -> list[int]:
        """Encode one segment; decompose OOV clusters to codepoints."""
        if piece in self.char2idx:
            return [self.char2idx[piece]]
        return [self.char2idx.get(ch, self.unk_idx) for ch in piece]

    def decode(self, token_ids: list[int], clean: bool = True) -> str:
        """Decode token ids to text.

        Args:
            token_ids: Token ids.
            clean: Apply Netra's ``clean_text`` cleanup (default True).
        """
        result: list[str] = []
        for idx in token_ids:
            if idx == self.sos_idx or idx == self.pad_idx:
                continue
            if idx == self.eos_idx:
                break
            if idx == self.unk_idx:
                result.append(" ")
                continue
            char = self.idx2char.get(idx, "")
            if len(char) > 1 and char.startswith("<") and char.endswith(">"):
                result.append(" ")
                continue
            result.append(char)

        text = "".join(result)
        return clean_text(text) if clean else text

    def __len__(self) -> int:
        return self.vocab_size
