# Netra cluster tokenizer — design spec

Date: 2026-12-02
Status: awaiting review
Scope: Phase 2 of the Netra alignment (Phase 1 = BiLSTM, already implemented)

## 1. Context

The model's decoder is 2,101-way and was warm-started from Netra's
`khmerocr_cluster_ar.pth`. Netra's vocabulary is a mix of Khmer Character
Clusters (KCC) and single characters; the current `SimpleTokenizer` is
character-level and points at a missing `data/vocab.json`. It therefore cannot
represent the 1,922 multi-codepoint cluster tokens, and its ids do not align
with the warm-started decoder.

Verified from the published artifacts:

- `pytorch/char2idx_cluster.json` has **2,101 entries**.
- Specials: `<pad>` 0, `<unk>` 1, `<sos>` 2, `<eos>` 3, `<mask>` 2100.
- **1,922 entries are multi-codepoint KCC tokens** (e.g. `ជា` 178, `ប្រ` 184,
  `ស្ដូ` 2097).
- `char2idx.json` is only the 124-token character fallback, not the trained
  vocabulary.
- Netra's `ClusterTokenizer` segments text with `MultiScriptSegmenter`
  (KCC for Khmer, per-character for Latin/digits/other), encodes each piece,
  decomposes out-of-vocabulary clusters to codepoints, and runs `clean_text`
  on decode.

## 2. Goals

- Use Netra's real 2,101-token cluster vocabulary end to end (train, eval,
  precompute).
- Port KCC segmentation and `clean_text` so multi-codepoint tokens are
  reachable and ids match the Netra decoder.
- Keep the existing `SimpleTokenizer` import path working, including the
  built-in fallback when no vocab file is present.
- Default `decode` to Netra parity: `clean=True`.

## 3. Non-goals

- No model or architecture change (no chunking, SE-CNN, or decoder changes).
- No retraining or CER improvement work; this makes the existing decoder's
  vocabulary meaningful.
- No dependency on the Netra package or network access at runtime.

## 4. Design

### 4.1 Vendored vocabulary

Add `data/netra/char2idx_cluster.json`, copied verbatim from
`Netra-Lab/Netra-OCR/pytorch/char2idx_cluster.json` (43,726 bytes, 2,101
entries). Add `data/netra/README.md` recording the source URL, SHA/size,
and licence/attribution:

- Netra repository code is MIT.
- The Hugging Face model card marks the weights `license: other` (mixed);
  the vocabulary file is part of the same published artifact. Note this before
  commercial redistribution.

`idx2char` is derived at load time; no second file is vendored.

### 4.2 New package `src/deitnetra/text/`

`segmenters.py`:
- `detect_script(ch)` → `"khmer"` for U+1780–U+17FF, `"latin"` for ASCII
  letters, `"digit"` for ASCII digits, else `"other"`.
- `KCCSegmenter` implementing Netra's boundary rule: start a new cluster
  before a consonant, independent vowel, Khmer symbol/digit/lunar-date
  character, unless the current character is COENG (`្`), which always glues
  to the following subscript consonant. Trailing vowel signs and diacritics
  ride along.
- `LatinCharSegmenter` and `CharSegmenter` (one token per character).
- `MultiScriptSegmenter`: `itertools.groupby` by `detect_script`, route each
  run to its segmenter.

`postprocess.py`:
- `clean_text(text, max_repeat=3)` ported from Netra: strip replacement/control
  characters, bypass for MRZ lines, collapse runaway repeated characters and
  clusters, collapse repeated whitespace tokens, normalize whitespace.

`tokenizer.py`:
```python
class ClusterTokenizer:
    def __init__(self, vocab_path: str | Path | None = None,
                 segmenter: MultiScriptSegmenter | None = None): ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids: list[int], clean: bool = True) -> str: ...
    vocab_size: int
    sos_idx / eos_idx / pad_idx / unk_idx: int
```
- With a path: load `{token: id}` JSON, derive `idx2char`, resolve specials
  with 0/1/2/3 fallbacks.
- With no path or a missing file: build the current built-in Khmer character
  map (specials 0–3, Khmer characters from 4) so existing callers and tests
  keep working.
- `encode`: `[sos] + pieces + [eos]`; for each segment, use the vocab entry if
  present, else emit each codepoint's id (`unk` only when a codepoint is
  absent).
- `decode(clean=True)`: skip sos/pad, stop at eos, map unk and other `<...>`
  specials to a space, join, then `clean_text` when `clean=True`. A raw decode
  is available with `clean=False`.
- `__len__` returns `vocab_size`.

### 4.3 Compatibility shim

`src/deitnetra/cli/tokenizer.py` becomes a compatibility re-export:
```python
from ..text.tokenizer import ClusterTokenizer
SimpleTokenizer = ClusterTokenizer
```
This keeps `from .tokenizer import SimpleTokenizer` in `cli/train.py`,
`cli/evaluate.py`, `distill/precompute.py`, and existing tests working. The
old character fallback behavior is preserved by `ClusterTokenizer(None)`.

### 4.4 Configuration and call sites

- `configs/base.yaml` → `tokenizer.char2idx_json: "data/netra/char2idx_cluster.json"`.
- `cli/train.py` already builds `SimpleTokenizer(config.tokenizer.char2idx_json)`;
  no change beyond the shim.
- `cli/evaluate.py` changes `SimpleTokenizer()` to
  `SimpleTokenizer(config.tokenizer.char2idx_json)`.
- `cli/precompute.py` gains `--vocab` (default
  `data/netra/char2idx_cluster.json`) and passes
  `SimpleTokenizer(args.vocab)` into `precompute_teacher`.
- `collate_fn` is unchanged; it already uses `encode`, `pad_idx`, and
  `eos_idx`.

### 4.5 Data flow

`text → MultiScriptSegmenter → KCC/Latin/char pieces → vocab ids → collate →
model (2,101-way) → decode → clean_text (default)`.

Sequence lengths shrink relative to per-codepoint encoding (Netra reports
~43% shorter Khmer sequences), so token-budget batching will pack more lines
per batch; existing batching logic already recomputes from the tokenizer's
output.

## 5. Testing

New/updated `tests/test_tokenizer.py`:

1. **Vendored vocab**: `ClusterTokenizer(vocab_path)` reports `vocab_size ==
   2101`, specials 0/1/2/3, and `<mask>` at 2100.
2. **KCC segmentation**: `សាលាក្តី` → `["សា", "លា", "ក្តី"]`; `ស្ត្រី` is one
   cluster; a mixed `"ABC 123"` run is per-character.
3. **Script dispatch**: Khmer/Latin/digit/other runs are routed separately.
4. **Roundtrip**: encode then decode recovers a Khmer sentence and a mixed
   Khmer+Latin+digit string.
5. **OOV decomposition**: a rare cluster absent from the vocab is emitted as
   its codepoints, and `<unk>` is used only for absent codepoints.
6. **Clean flag**: `decode(ids, clean=True)` collapses repeated tokens;
   `clean=False` preserves them.
7. **Fallback**: `ClusterTokenizer(None)` still builds the built-in map and
   roundtrips Khmer.
8. **Compression**: a sample line encodes to fewer ids than `len(text)`.
9. **Integration**: `collate_fn` with the real tokenizer yields labels with
   ids < 2101 and correct `eos`/`pad`; a model forward accepts them.

Focused command:

```powershell
cd C:\Users\soeng\Documents\Projects\DeiTNetraOCR
$env:PYTHONPATH='src'
& 'C:\Users\soeng\Documents\Projects\CrPuOCR\.venv\Scripts\python.exe' -m pytest tests/test_tokenizer.py -q
```

Acceptance also requires the full suite and a smoke run with the real Netra
checkpoint:

```powershell
& 'C:\...\python.exe' -m deitnetra.cli.train --config configs/base.yaml `
  --train-manifest data/test_manifest.tsv --dev-manifest data/test_manifest.tsv `
  --epochs 1 --max-steps 1 --batch-tokens 2048 --max-images 4 --device cpu `
  --init-netra <path-to-khmerocr_cluster_ar.pth> --out-dir artifacts/tokenizer_run
```

Expected: 40 decoder + 8 BiLSTM tensors loaded, labels encoded with the cluster
vocab, exit 0.

## 6. Risks

- **Id alignment**: the vendored vocab must be byte-identical to the Netra
  checkpoint's vocabulary; any edit breaks the warm start. Record the source
  SHA and do not "fix" entries.
- **`clean_text` masks errors**: default `clean=True` follows Netra and can
  flatter CER; tests keep `clean=False` available for raw evaluation.
- **Segmentation edge cases**: lunar-date characters, COENG stacks, and mixed
  scripts; the ported rule and tests cover the documented cases.
- **Unk rendering changes**: the old tokenizer printed `"?"`; Netra prints a
  space. This is intentional parity.
- **Sequence lengths shrink**, changing batch composition and step counts; the
  token-budget sampler already keys off tokenizer output.

## 7. Acceptance criteria

- `data/netra/char2idx_cluster.json` exists with exactly 2,101 entries.
- `ClusterTokenizer` reproduces KCC segmentation and the 2,101-token ids;
  `SimpleTokenizer` imports still work.
- Train/eval/precompute use the cluster vocab from config.
- `pytest tests -q` passes; the real-checkpoint smoke succeeds with cluster
  labels.
- No model/architecture files change in this phase.
