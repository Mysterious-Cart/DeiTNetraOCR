# Netra Cluster Tokenizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the character-level fallback with Netra's real 2,101-token KCC vocabulary, KCC segmentation, and `clean_text` decode.

**Architecture:** Vendor `char2idx_cluster.json`; add `src/deitnetra/text/` (segmenters, postprocess, `ClusterTokenizer`); keep `SimpleTokenizer` as a compatibility re-export; point config and call sites at the cluster vocab.

**Tech Stack:** Python 3.8+, PyTorch (tests only), pytest, JSON.

**Spec:** `docs/superpowers/specs/2026-12-02-netra-tokenizer-design.md`

## Global Constraints

- The vendored `data/netra/char2idx_cluster.json` must be byte-identical to Netra's published file: **43,726 bytes, 2,101 entries**, `<pad>`0 `<unk>`1 `<sos>`2 `<eos>`3, `<mask>`2100. Do not edit entries.
- `decode(ids, clean=True)` is the default (Netra parity); `clean=False` must remain available for raw tests.
- No model or architecture file changes in this phase.
- `SimpleTokenizer` imports must keep working.
- Commands run from the repo root with `$env:PYTHONPATH='src'` and `C:\Users\soeng\Documents\Projects\CrPuOCR\.venv\Scripts\python.exe`.
- No git repository: commit steps are conditional; skip if `git rev-parse` fails.

## Review Focus

- Khmer punctuation, digits, and lunar-date characters must start/end clusters correctly rather than gluing to a neighbour.
- COENG (`្`) must glue forward, including multi-subscript stacks (`ស្ត្រី`).
- Out-of-vocabulary clusters must decompose to codepoints; `<unk>` only for absent codepoints.
- Mixed Khmer/Latin/digit runs must segment per script without merging.
- `<mask>` and other `<...>` specials must never be emitted literally on decode.
- A missing/None vocab path must still produce a working fallback tokenizer.

---

### Task 1: Vendor the cluster vocabulary + attribution

**Files:**
- Create: `data/netra/char2idx_cluster.json`
- Create: `data/netra/README.md`
- Test: `tests/test_tokenizer.py`

**Interfaces:**
- Produces: the JSON file consumed by `ClusterTokenizer`.

- [ ] **Step 1: Write the failing test**

```python
import json
from pathlib import Path

VOCAB = Path("data/netra/char2idx_cluster.json")


def test_vendored_vocab():
    data = json.loads(VOCAB.read_text(encoding="utf-8"))
    assert len(data) == 2101
    assert data["<pad>"] == 0 and data["<unk>"] == 1
    assert data["<sos>"] == 2 and data["<eos>"] == 3
    assert data["<mask>"] == 2100
    multi = [k for k in data if not k.startswith("<") and len(k) > 1]
    assert len(multi) >= 1900
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `...python.exe -m pytest tests/test_tokenizer.py::test_vendored_vocab -q`
Expected: FAIL with `FileNotFoundError`.

- [ ] **Step 3: Vendor the file**

```powershell
New-Item -ItemType Directory -Force data/netra | Out-Null
Invoke-WebRequest -Uri 'https://huggingface.co/Netra-Lab/Netra-OCR/resolve/main/pytorch/char2idx_cluster.json' -OutFile 'data/netra/char2idx_cluster.json'
(Get-Item data/netra/char2idx_cluster.json).Length   # expect 43726
```

Write `data/netra/README.md` with the source URL, size, the 2,101/special-id
facts, and the attribution: Netra repository code is MIT; the Hugging Face
model card marks the weights `license: other` (mixed), so check before
commercial redistribution.

- [ ] **Step 4: Run the test and confirm it passes**

Run: `...python.exe -m pytest tests/test_tokenizer.py::test_vendored_vocab -q`
Expected: 1 passed.

- [ ] **Step 5: Commit (conditional)**

```bash
git add data/netra tests/test_tokenizer.py
git commit -m "data: vendor Netra cluster vocabulary"
```

---

### Task 2: Segmenters and postprocessing

**Files:**
- Create: `src/deitnetra/text/__init__.py`
- Create: `src/deitnetra/text/segmenters.py`
- Create: `src/deitnetra/text/postprocess.py`
- Test: `tests/test_tokenizer.py`

**Interfaces:**
- Produces: `detect_script(ch: str) -> str`
- Produces: `MultiScriptSegmenter.segment(text: str) -> list[str]`
- Produces: `clean_text(text: str, max_repeat: int = 3) -> str`

- [ ] **Step 1: Write the failing tests**

```python
from deitnetra.text.segmenters import MultiScriptSegmenter, detect_script
from deitnetra.text.postprocess import clean_text


def test_detect_script():
    assert detect_script("ក") == "khmer"
    assert detect_script("A") == "latin"
    assert detect_script("7") == "digit"
    assert detect_script(" ") == "other"


def test_kcc_examples():
    seg = MultiScriptSegmenter()
    assert seg.segment("សាលាក្តី") == ["សា", "លា", "ក្តី"]
    assert seg.segment("ស្ត្រី") == ["ស្ត្រី"]


def test_mixed_script_segmentation():
    pieces = MultiScriptSegmenter().segment("កABC12")
    assert pieces[0] == "ក"
    assert "".join(pieces) == "កABC12"
    assert all(len(p) == 1 for p in pieces[1:])


def test_clean_text_collapses_repeats():
    assert clean_text("អាយុ អាយុ") == "អាយុ"
    assert clean_text("kkkkk") == "k"
```

- [ ] **Step 2: Run and confirm failure**

Run: `...python.exe -m pytest tests/test_tokenizer.py -q`
Expected: FAIL with `ModuleNotFoundError: deitnetra.text.segmenters`.

- [ ] **Step 3: Implement**

Port Netra's logic (MIT):
- `segmenters.py`: Khmer range check, consonant/independent-vowel/symbol/
  digit/lunar sets, COENG glue rule, `KCCSegmenter`, per-character
  `LatinCharSegmenter`/`CharSegmenter`, `MultiScriptSegmenter` with
  `itertools.groupby`.
- `postprocess.py`: `clean_text` with the noise regex, MRZ guard, repeated
  single-character/cluster/token collapse, whitespace normalization.
- `text/__init__.py`: re-export the three public names.

- [ ] **Step 4: Run and confirm pass**

Run: `...python.exe -m pytest tests/test_tokenizer.py -q`
Expected: all current tests pass.

- [ ] **Step 5: Commit (conditional)**

```bash
git add src/deitnetra/text tests/test_tokenizer.py
git commit -m "feat: add KCC segmentation and text cleanup"
```

---

### Task 3: `ClusterTokenizer` and compatibility shim

**Files:**
- Create: `src/deitnetra/text/tokenizer.py`
- Modify: `src/deitnetra/cli/tokenizer.py` (re-export)
- Test: `tests/test_tokenizer.py`

**Interfaces:**
- Consumes: segmenters, `clean_text`, vendored vocab.
- Produces: `ClusterTokenizer(vocab_path: str | Path | None = None, segmenter=None)` with
  `.encode(text) -> list[int]`, `.decode(token_ids, clean=True) -> str`,
  `.vocab_size`, `.sos_idx`, `.eos_idx`, `.pad_idx`, `.unk_idx`.
- Produces: `SimpleTokenizer` as an alias in `cli/tokenizer.py`.

- [ ] **Step 1: Write the failing tests**

```python
from deitnetra.text.tokenizer import ClusterTokenizer

VOCAB = "data/netra/char2idx_cluster.json"


def test_vocab_and_specials():
    t = ClusterTokenizer(VOCAB)
    assert t.vocab_size == 2101
    assert (t.pad_idx, t.unk_idx, t.sos_idx, t.eos_idx) == (0, 1, 2, 3)


def test_roundtrip():
    t = ClusterTokenizer(VOCAB)
    text = "សួស្តី ABC 123"
    assert t.decode(t.encode(text)) == text


def test_oov_cluster_decomposes():
    t = ClusterTokenizer(VOCAB)
    del t.char2idx["សា"]              # force an OOV cluster
    ids = t.encode("សា")
    assert ids == [t.sos_idx, t.char2idx["ស"], t.char2idx["ា"], t.eos_idx]


def test_clean_flag():
    t = ClusterTokenizer(VOCAB)
    ids = t.encode("អាយុ អាយុ")
    assert t.decode(ids, clean=True) == "អាយុ"
    assert "អាយុ អាយុ" in t.decode(ids, clean=False)


def test_fallback_without_vocab():
    t = ClusterTokenizer(None)
    assert t.vocab_size > 4
    assert t.decode(t.encode("ក")) == "ក"


def test_compression():
    t = ClusterTokenizer(VOCAB)
    text = "សាលាក្តី"
    assert len(t.encode(text)) - 2 < len(text)
```

- [ ] **Step 2: Run and confirm failure**

Run: `...python.exe -m pytest tests/test_tokenizer.py -q`
Expected: FAIL with `ModuleNotFoundError: deitnetra.text.tokenizer`.

- [ ] **Step 3: Implement**

- `ClusterTokenizer`: load JSON if the path exists; otherwise build the current
  built-in Khmer map (specials 0–3, chars from 4). `encode` = sos + segmented
  pieces (vocab hit or codepoint decomposition) + eos. `decode`: skip sos/pad,
  stop eos, map unk/other `<...>` to space, join, `clean_text` when clean.
- `cli/tokenizer.py`: replace the old class body with
  `from ..text.tokenizer import ClusterTokenizer` and
  `SimpleTokenizer = ClusterTokenizer`.

- [ ] **Step 4: Run and confirm pass**

Run: `...python.exe -m pytest tests/test_tokenizer.py -q`
Expected: all tests pass.

- [ ] **Step 5: Commit (conditional)**

```bash
git add src/deitnetra/text/tokenizer.py src/deitnetra/cli/tokenizer.py tests/test_tokenizer.py
git commit -m "feat: add Netra cluster tokenizer"
```

---

### Task 4: Config and call sites

**Files:**
- Modify: `configs/base.yaml`
- Modify: `src/deitnetra/cli/evaluate.py`
- Modify: `src/deitnetra/cli/precompute.py`
- Test: `tests/test_tokenizer_config.py`

**Interfaces:**
- Consumes: `ClusterTokenizer` via the `SimpleTokenizer` alias.
- Produces: `--vocab` on precompute; config path used by train/eval.

- [ ] **Step 1: Write the failing tests**

```python
import json
from pathlib import Path

import yaml


def test_base_config_points_to_existing_cluster_vocab():
    cfg = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    path = Path(cfg["tokenizer"]["char2idx_json"])
    assert path.name == "char2idx_cluster.json"
    assert path.exists()
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 2101


def test_precompute_has_vocab_arg(monkeypatch):
    import sys
    from deitnetra.cli.precompute import parse_args
    monkeypatch.setattr(sys, "argv", [
        "prog", "--manifest", "m.tsv", "--out-dir", "o",
    ])
    a = parse_args()
    assert a.vocab.endswith("char2idx_cluster.json")
```

- [ ] **Step 2: Run and confirm failure**

Run: `...python.exe -m pytest tests/test_tokenizer_config.py -q`
Expected: FAIL (config still points to `data/vocab.json`; no `--vocab`).

- [ ] **Step 3: Implement**

- `configs/base.yaml`: `tokenizer.char2idx_json: "data/netra/char2idx_cluster.json"`.
- `cli/evaluate.py`: `SimpleTokenizer(config.tokenizer.char2idx_json)`.
- `cli/precompute.py`: add `--vocab` (default `data/netra/char2idx_cluster.json`)
  and pass `SimpleTokenizer(args.vocab)` into `precompute_teacher`.

- [ ] **Step 4: Run and confirm pass**

Run: `...python.exe -m pytest tests/test_tokenizer_config.py -q`
Expected: 2 passed.

- [ ] **Step 5: Commit (conditional)**

```bash
git add configs/base.yaml src/deitnetra/cli/evaluate.py src/deitnetra/cli/precompute.py tests/test_tokenizer_config.py
git commit -m "cfg: use the Netra cluster vocabulary"
```

---

### Task 5: Integration tests and real-checkpoint smoke

**Files:**
- Create: `tests/test_tokenizer_integration.py`
- Modify: `README.md` (tokenizer note)

**Interfaces:**
- Consumes: `ClusterTokenizer`, `collate_fn`, `DeiTNetraOCR`.

- [ ] **Step 1: Write the failing integration tests**

```python
import torch
from deitnetra.config import ModelConfig
from deitnetra.data.collate import collate_fn
from deitnetra.model.model import DeiTNetraOCR
from deitnetra.text.tokenizer import ClusterTokenizer

VOCAB = "data/netra/char2idx_cluster.json"


def test_collate_uses_cluster_ids():
    tok = ClusterTokenizer(VOCAB)
    batch = [(torch.randn(1, 16, 64), "សាលាក្តី", "p")]
    out = collate_fn(batch, tok, max_len=32)
    ids = out["labels"][0, : out["label_lengths"][0]].tolist()
    assert ids[0] == tok.sos_idx and ids[-1] == tok.eos_idx
    assert all(0 <= i < 2101 for i in ids)


def test_model_forward_with_cluster_labels():
    tok = ClusterTokenizer(VOCAB)
    out = collate_fn([(torch.randn(1, 16, 64), "សាលាក្តី", "p")], tok, max_len=32)
    m = DeiTNetraOCR(ModelConfig(vocab_size=2101, d_model=32, nhead=4,
                                num_encoder_layers=1, num_decoder_layers=1,
                                dim_feedforward=64, layer_scale_init=0.0))
    logits = m(out["images"], out["labels"], out["label_lengths"])
    assert logits.shape[-1] == 2101
```

- [ ] **Step 2: Run and confirm failure or pass**

Run: `...python.exe -m pytest tests/test_tokenizer_integration.py -q`
Expected: PASS once Task 3 exists; if it fails, fix the integration (not the test) and re-run.

- [ ] **Step 3: Document**

Add a short README note: the tokenizer now uses `data/netra/char2idx_cluster.json`
(2,101 KCC tokens), `decode` applies `clean_text` by default, and the vocab must
not be edited because ids must match the Netra decoder.

- [ ] **Step 4: Run the full suite**

Run: `...python.exe -m pytest tests -q`
Expected: all tests pass.

- [ ] **Step 5: Real-checkpoint smoke**

```powershell
& 'C:\...\python.exe' -m deitnetra.cli.train --config configs/base.yaml `
  --train-manifest data/test_manifest.tsv --dev-manifest data/test_manifest.tsv `
  --epochs 1 --max-steps 1 --batch-tokens 2048 --max-images 4 --device cpu `
  --init-netra "C:\Users\soeng\AppData\Local\Temp\opencode\netra_cluster_ar.pth" `
  --out-dir artifacts/tokenizer_run
```

Expected: 40 decoder + 8 BiLSTM tensors loaded, cluster-encoded labels, exit 0,
checkpoint written.

- [ ] **Step 6: Commit (conditional)**

```bash
git add tests/test_tokenizer_integration.py README.md
git commit -m "test: cover cluster tokenizer integration"
```

---

## Self-Review

- **Spec coverage:** vendored vocab (T1), KCC/clean (T2), tokenizer/shim (T3), config/call sites (T4), integration/smoke (T5). Gaps: none.
- **Step scan:** each step has one checkable action; no TBD.
- **Type consistency:** `ClusterTokenizer`, `MultiScriptSegmenter`, `clean_text`, `SimpleTokenizer` used consistently.
- **Review Focus:** lunar/punctuation (T2), COENG (T2), OOV (T3), mixed scripts (T2/T3), `<mask>` (T3), fallback (T3).
