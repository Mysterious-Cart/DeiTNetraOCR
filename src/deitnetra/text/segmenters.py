"""Script-dispatch tokenization.

Each script gets its own segmenter: Khmer uses Khmer Character Clusters (KCC),
while Latin, digits, and other characters use one token per code point. Text is
split into maximal same-script runs and routed to the matching segmenter.
"""

from __future__ import annotations

from itertools import groupby
from typing import Protocol

KHMER_RANGE = (0x1780, 0x17FF)


class ScriptSegmenter(Protocol):
    def segment(self, text: str) -> list[str]:
        ...


def detect_script(ch: str) -> str:
    """Classify a single character into a script tag."""
    cp = ord(ch)
    if KHMER_RANGE[0] <= cp <= KHMER_RANGE[1]:
        return "khmer"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if ch.isascii() and ch.isdigit():
        return "digit"
    return "other"


# Consonants + independent vowels can start a cluster.
_CONSONANTS = "កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវឝឞសហឡ"
_INDEPENDENT_VOWELS = "អឣឤឥឦឧឨឩឪឫឬឭឮឯឰឱឲឳ"
_KHCONST = set(_CONSONANTS + _INDEPENDENT_VOWELS)

# Dependent vowel signs and diacritics that ride along with a cluster.
_KHVOWEL = set("ាិីឹឺុូួើឿៀេែៃោៅំះៈ")

# COENG (subjoin marker) never starts a cluster; it glues forward.
_KHSUB = "្"

_KHDIAC = set("៉៊់៌៍៎៏័៑៝")

# Punctuation, digits, and lunar-date marks are always their own cluster.
_KHSYM = set("។៕៖ៗ៘៙៚ ")
_KHNUMBER = set("០១២៣៤៥៦៧៨៩")
_KHLUNAR = set(chr(cp) for cp in range(0x19E0, 0x1A00))


def _is_khmer_char(ch: str) -> bool:
    return KHMER_RANGE[0] <= ord(ch) <= KHMER_RANGE[1] or ch in _KHSYM or ch in _KHLUNAR


def _is_start_of_kcc(ch: str) -> bool:
    if _is_khmer_char(ch):
        return ch in _KHCONST or ch in _KHSYM or ch in _KHNUMBER or ch in _KHLUNAR
    return True


def segment_kcc(text: str) -> list[str]:
    """Segment a run of Khmer text into Khmer Character Clusters."""
    segs: list[str] = []
    cur = ""
    for i, c in enumerate(text):
        cur += c
        nextchar = text[i + 1] if i + 1 < len(text) else ""
        if nextchar == "" or (_is_start_of_kcc(nextchar) and c != _KHSUB):
            segs.append(cur)
            cur = ""
    if cur:
        segs.append(cur)
    return segs


class KCCSegmenter:
    def segment(self, text: str) -> list[str]:
        return segment_kcc(text)


class LatinCharSegmenter:
    def segment(self, text: str) -> list[str]:
        return list(text)


class CharSegmenter:
    """Fallback segmenter: one token per character."""

    def segment(self, text: str) -> list[str]:
        return list(text)


_DEFAULT_SEGMENTERS: dict[str, ScriptSegmenter] = {
    "khmer": KCCSegmenter(),
    "latin": LatinCharSegmenter(),
    "digit": CharSegmenter(),
    "other": CharSegmenter(),
}


class MultiScriptSegmenter:
    """Split text into same-script runs and route each to its segmenter."""

    def __init__(self, segmenters: dict[str, ScriptSegmenter] | None = None) -> None:
        self.segmenters = segmenters if segmenters is not None else _DEFAULT_SEGMENTERS

    def segment(self, text: str) -> list[str]:
        pieces: list[str] = []
        for script, group in groupby(text, key=detect_script):
            run = "".join(group)
            pieces.extend(self.segmenters[script].segment(run))
        return pieces
