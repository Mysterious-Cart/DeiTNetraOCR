"""Tests for SimpleTokenizer and precompute shard metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deitnetra.cli.tokenizer import SimpleTokenizer
from deitnetra.distill.precompute import build_shard_metadata

from deitnetra.text.segmenters import MultiScriptSegmenter, detect_script, segment_kcc
from deitnetra.text.postprocess import clean_text
from deitnetra.text.tokenizer import ClusterTokenizer

VOCAB_PATH = Path("data/netra/char2idx_cluster.json")


def test_detect_script() -> None:
    assert detect_script("ក") == "khmer"
    assert detect_script("A") == "latin"
    assert detect_script("7") == "digit"
    assert detect_script(" ") == "other"


def test_kcc_examples() -> None:
    seg = MultiScriptSegmenter()
    assert seg.segment("សាលាក្តី") == ["សា", "លា", "ក្តី"]
    assert seg.segment("ស្ត្រី") == ["ស្ត្រី"]


def test_mixed_script_segmentation() -> None:
    pieces = MultiScriptSegmenter().segment("កABC12")
    assert pieces[0] == "ក"
    assert "".join(pieces) == "កABC12"
    assert all(len(p) == 1 for p in pieces[1:])


def test_clean_text_collapses_repeats() -> None:
    assert clean_text("អាយុ អាយុ") == "អាយុ"
    assert clean_text("kkkkk") == "k"


def test_clean_text_preserves_word_boundaries() -> None:
    assert clean_text("ប្រជាជន នៅទីនេះ") == "ប្រជាជន នៅទីនេះ"
    assert clean_text("ក្រុមហ៊ុន នឹង") == "ក្រុមហ៊ុន នឹង"
    assert clean_text("ប្រទេស ស្រីលង្កា") == "ប្រទេស ស្រីលង្កា"


def test_kcc_punctuation_digit_lunar() -> None:
    seg = MultiScriptSegmenter()
    assert seg.segment("ក។") == ["ក", "។"]
    assert seg.segment("១២") == ["១", "២"]
    assert segment_kcc("ក\u19E0") == ["ក", "\u19E0"]


def test_mask_and_unk_decode() -> None:
    t = ClusterTokenizer(VOCAB_PATH)
    assert t.decode([t.sos_idx, 2100, t.eos_idx]) == ""
    assert t.decode([t.sos_idx, t.unk_idx, t.eos_idx], clean=False) == " "
    assert t.encode("\U0001F600") == [t.sos_idx, t.unk_idx, t.eos_idx]


def test_vocab_and_specials() -> None:
    t = ClusterTokenizer(VOCAB_PATH)
    assert t.vocab_size == 2101
    assert (t.pad_idx, t.unk_idx, t.sos_idx, t.eos_idx) == (0, 1, 2, 3)


def test_roundtrip() -> None:
    t = ClusterTokenizer(VOCAB_PATH)
    text = "សួស្តី ABC 123"
    assert t.decode(t.encode(text)) == text


def test_oov_cluster_decomposes() -> None:
    t = ClusterTokenizer(VOCAB_PATH)
    del t.char2idx["សា"]
    assert t.encode("សា") == [t.sos_idx, t.char2idx["ស"], t.char2idx["ា"], t.eos_idx]


def test_clean_flag() -> None:
    t = ClusterTokenizer(VOCAB_PATH)
    ids = t.encode("អាយុ អាយុ")
    assert t.decode(ids, clean=True) == "អាយុ"
    assert "អាយុ អាយុ" in t.decode(ids, clean=False)


def test_fallback_without_vocab() -> None:
    t = ClusterTokenizer(None)
    assert t.vocab_size > 4
    assert t.decode(t.encode("ក")) == "ក"


def test_compression() -> None:
    t = ClusterTokenizer(VOCAB_PATH)
    text = "សាលាក្តី"
    assert len(t.encode(text)) - 2 < len(text)


def test_vendored_vocab() -> None:
    data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    assert len(data) == 2101
    assert data["<pad>"] == 0 and data["<unk>"] == 1
    assert data["<sos>"] == 2 and data["<eos>"] == 3
    assert data["<mask>"] == 2100
    multi = [k for k in data if not k.startswith("<") and len(k) > 1]
    assert len(multi) == 1922


def test_vocab_integrity_pin() -> None:
    raw = VOCAB_PATH.read_bytes()
    assert len(raw) == 43726
    assert hashlib.sha256(raw).hexdigest() == (
        "d55b8578e66dd4069f3abdaf01d0993f8526587dbebec78dcbcd15c514a6268b"
    )


def test_loads_vocab_json(tmp_path: Path) -> None:
    vocab = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3, "a": 4, "b": 5}
    vocab_file = tmp_path / "vocab.json"
    vocab_file.write_text(json.dumps(vocab), encoding="utf-8")

    tokenizer = SimpleTokenizer(vocab_file)

    assert tokenizer.vocab_size == 6
    assert tokenizer.encode("ab") == [2, 4, 5, 3]
    assert tokenizer.decode([2, 4, 5, 3]) == "ab"


def test_missing_vocab_falls_back() -> None:
    tokenizer = SimpleTokenizer("does/not/exist.json")

    assert tokenizer.vocab_size > 4
    assert tokenizer.decode(tokenizer.encode("ក")) == "ក"


def test_build_shard_metadata_positions() -> None:
    metadata = build_shard_metadata(
        positions=[3, 2],
        row_starts=[0, 2],
        row_ends=[2, 4],
        shard_size=2,
    )

    assert len(metadata) == 2
    assert metadata[0]["positions"] == 3
    assert metadata[0]["row_start"] == 0
    assert metadata[0]["row_end"] == 2
    assert metadata[1]["positions"] == 2
    assert metadata[1]["row_start"] == 2
    assert metadata[1]["row_end"] == 4
