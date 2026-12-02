"""Decode cleanup.

Ported from Netra OCR's ``postprocess.clean_text``. It removes control/noise
characters and collapses runaway repeats produced by the decoder, while keeping
legitimate repeated ``<`` filler on passport/ID MRZ lines.
"""

from __future__ import annotations

import re

_NOISE_CHARS = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")

# A 2-20 character non-space cluster repeated 2+ times, e.g. "រាំរាំ".
_REPEAT_CLUSTER = re.compile(r"(\S{2,20}?)\1{1,}")

_MRZ_CHARS = re.compile(r"[A-Z0-9<]")


def _is_mrz_line(text: str) -> bool:
    stripped = text.replace(" ", "")
    if len(stripped) < 10 or "<<" not in stripped:
        return False
    return len(_MRZ_CHARS.findall(stripped)) / len(stripped) >= 0.85


def clean_text(text: str, max_repeat: int = 3) -> str:
    """Clean up raw OCR decoder output.

    Steps: strip noise/control chars; on MRZ lines stop after whitespace
    normalization; otherwise collapse repeated single characters, repeated
    clusters within words, and repeated whitespace-separated tokens.
    """
    text = _NOISE_CHARS.sub("", text)
    if _is_mrz_line(text):
        return re.sub(r"\s{2,}", " ", text).strip()

    text = re.sub(r"(.)\1{" + str(max_repeat) + r",}", r"\1", text)

    for _ in range(3):
        collapsed = _REPEAT_CLUSTER.sub(r"\1", text)
        if collapsed == text:
            break
        text = collapsed

    # Collapse consecutive duplicate whole tokens. Netra's regex is unanchored,
    # so a token suffix could match the next word and delete a real character
    # ("ក្រុមហ៊ុន នឹង" -> "ក្រុមហ៊ុនឹង"). Word-level comparison is unambiguous.
    tokens = text.split()
    deduped = [t for i, t in enumerate(tokens) if i == 0 or t != tokens[i - 1]]
    return " ".join(deduped)
