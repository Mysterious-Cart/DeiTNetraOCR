# BiLSTM Context Smoother Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in one-layer bidirectional LSTM between the DeiT encoder memory adapter and the decoder, and load the decoder + BiLSTM from the published Netra checkpoint.

**Architecture:** `BidirectionalContext` wraps `nn.LSTM(width, width//2, 1, bidirectional=True)` and runs packed over padding. `DeiTNetraOCR.encode_batch` applies it after `mem_proj`, on an explicitly flattened `(B, S, d)` memory. `train/weights.py` gains Netra-format mappings for the decoder, BiLSTM, and a distilled-DeiT encoder seed that excludes CLS/DIST.

**Tech Stack:** Python 3.8+, PyTorch, pytest.

**Spec:** `docs/superpowers/specs/2026-12-02-bilstm-context-design.md`

## Global Constraints

- `use_bilstm` defaults to `False`; with it off, parameter count, state keys, and forward output must be unchanged.
- At `d_model=384`, enabling the BiLSTM adds exactly `887,808` parameters.
- BiLSTM shape: input `width`, hidden `width//2`, 1 layer, bidirectional, output `width`. `width` must be even.
- No `cls_token` / `dist_token` parameters may exist in the model; the distilled DeiT seed loads 50 tensors (48 block + 2 final norm).
- All commands run from the repo root with `$env:PYTHONPATH='src'` and `C:\Users\soeng\Documents\Projects\CrPuOCR\.venv\Scripts\python.exe`.
- The workspace is not a git repository. Commit steps are conditional: run `git rev-parse --is-inside-work-tree` first; if it fails, skip the commit and continue.

## Review Focus

- All-padding / zero-length rows must not raise inside `pack_padded_sequence`.
- Odd `width` must raise rather than silently producing `width-1` output.
- A checkpoint with missing or mis-shaped keys must fail loudly for the warm-start loaders, not silently random-init.
- `use_bilstm=False` must leave the state dict and output bit-identical to today.
- Mask and `lengths` device/dtype: `lengths` must be on CPU for `pack_padded_sequence`; mask must be boolean.

---

### Task 1: `BidirectionalContext` component

**Files:**
- Create: `src/deitnetra/model/context.py`
- Test: `tests/test_bilstm.py`

**Interfaces:**
- Produces: `BidirectionalContext(width: int, layers: int = 1, dropout: float = 0.0)`
- Produces: `.forward(x: Tensor, padding_mask: Tensor | None = None) -> Tensor`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import torch
from deitnetra.model.context import BidirectionalContext


def test_shape_and_even_width_guard():
    m = BidirectionalContext(384)
    assert m(torch.randn(2, 7, 384)).shape == (2, 7, 384)
    with pytest.raises(ValueError):
        BidirectionalContext(383)


def test_padding_invariance():
    torch.manual_seed(0)
    m = BidirectionalContext(32).eval()
    x = torch.randn(1, 6, 32)
    mask = torch.zeros(1, 6, dtype=torch.bool)
    mask[0, 4:] = True
    y1 = m(x, mask)
    x2 = x.clone()
    x2[0, 4:] = 99.0
    y2 = m(x2, mask)
    assert torch.allclose(y1[0, :4], y2[0, :4], atol=1e-5)
    assert torch.allclose(y1[0, 4:], torch.zeros_like(y1[0, 4:]))


def test_all_padding_does_not_raise():
    m = BidirectionalContext(32)
    x = torch.randn(1, 5, 32)
    mask = torch.ones(1, 5, dtype=torch.bool)
    assert m(x, mask).shape == (1, 5, 32)


def test_single_layer_dropout_is_zero():
    assert BidirectionalContext(32, layers=1, dropout=0.1).lstm.dropout == 0.0
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `...python.exe -m pytest tests/test_bilstm.py -q`
Expected: FAIL with `ModuleNotFoundError: deitnetra.model.context`.

- [ ] **Step 3: Implement `src/deitnetra/model/context.py`**

```python
class BidirectionalContext(nn.Module):
    def __init__(self, width, layers=1, dropout=0.0):
        if width % 2:
            raise ValueError(f"BiLSTM width must be even, got {width}")
        self.lstm = nn.LSTM(width, width // 2, num_layers=layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)

    def forward(self, x, padding_mask=None):
        if padding_mask is None or not bool(padding_mask.any()):
            return self.lstm(x)[0]
        lengths = (~padding_mask).sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x.contiguous(), lengths,
                                      batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        return pad_packed_sequence(out, batch_first=True,
                                   total_length=x.size(1))[0]
```

Use `from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence`.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `...python.exe -m pytest tests/test_bilstm.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit (conditional)**

```bash
git add src/deitnetra/model/context.py tests/test_bilstm.py
git commit -m "feat: add packed bidirectional context module"
```

---

### Task 2: Config, model wiring, flatten contract, checkpoint roundtrip

**Files:**
- Modify: `src/deitnetra/config.py` (`ModelConfig`)
- Modify: `src/deitnetra/model/model.py` (`__init__`, `encode_batch`)
- Modify: `configs/base.yaml`
- Test: `tests/test_bilstm.py`

**Interfaces:**
- Consumes: `BidirectionalContext` from Task 1.
- Produces: `ModelConfig.use_bilstm: bool = False`, `ModelConfig.bilstm_layers: int = 1`.
- Produces: `DeiTNetraOCR.encoder_bilstm: BidirectionalContext | None`.
- Produces: `encode_batch` returns post-BiLSTM `(B, S, d_model)` and the unchanged `(B, S)` padding mask.

- [ ] **Step 1: Write the failing tests**

```python
from deitnetra.config import ModelConfig
from deitnetra.model.model import DeiTNetraOCR


def _cfg(**kw):
    base = dict(vocab_size=50, d_model=32, nhead=4, num_encoder_layers=1,
                num_decoder_layers=1, dim_feedforward=64,
                max_tokens_per_line=256, max_decode_len=32,
                layer_scale_init=0.0)
    base.update(kw)
    return ModelConfig(**base)


def test_flag_off_is_unchanged():
    off = DeiTNetraOCR(_cfg())
    assert off.encoder_bilstm is None
    assert not any(k.startswith("encoder_bilstm") for k in off.state_dict())


def test_flag_on_adds_exactly_887808_params():
    base = DeiTNetraOCR(ModelConfig(layer_scale_init=0.0))
    on = DeiTNetraOCR(ModelConfig(layer_scale_init=0.0, use_bilstm=True))
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(on) - n(base) == 887_808


def test_encode_batch_flattens_to_sequence_without_cls_dist():
    m = DeiTNetraOCR(_cfg(use_bilstm=True))
    memory, mask = m.encode_batch([torch.randn(1, 48, 128)])
    assert memory.shape == (1, 96, 32)          # 6 * 16 patches, no cls/dist
    assert mask.shape == (1, 96)
    assert not any("cls" in k or "dist" in k for k in m.state_dict())


def test_bilstm_gradients_flow():
    m = DeiTNetraOCR(_cfg(use_bilstm=True))
    images = [torch.randn(1, 16, 32)]
    labels = torch.tensor([[2, 4, 5, 3]])
    logits = m(images, labels, torch.tensor([4]))
    logits.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.encoder_bilstm.parameters())


def test_checkpoint_roundtrip_with_bilstm(tmp_path):
    from deitnetra.config import Config, DataConfig, TokenizerConfig, TrainConfig
    from deitnetra.train.checkpoint import load_checkpoint, save_checkpoint
    a = DeiTNetraOCR(_cfg(use_bilstm=True))
    cfg = Config(model=_cfg(use_bilstm=True), train=TrainConfig(),
                 data=DataConfig(), tokenizer=TokenizerConfig())
    path = tmp_path / "ck.pth"
    save_checkpoint(path, a, cfg, epoch=0, loss=1.0)
    b = DeiTNetraOCR(_cfg(use_bilstm=True))
    load_checkpoint(path, b)
    for k, v in a.state_dict().items():
        if k.startswith("encoder_bilstm"):
            assert torch.equal(v, b.state_dict()[k])
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `...python.exe -m pytest tests/test_bilstm.py -q`
Expected: FAIL because `use_bilstm` is not a `ModelConfig` field.

- [ ] **Step 3: Implement config and wiring**

- Add `use_bilstm: bool = False` and `bilstm_layers: int = 1` to `ModelConfig`.
- In `DeiTNetraOCR.__init__`, after `self.mem_proj`, set `self.encoder_bilstm = BidirectionalContext(config.d_model, config.bilstm_layers, config.dropout) if config.use_bilstm else None`.
- In `encode_batch`, after `mem_proj`:

```python
if self.encoder_bilstm is not None:
    memory = memory.reshape(memory.size(0), -1, memory.size(-1))
    memory = self.encoder_bilstm(memory, mask)
```

- Add `use_bilstm: false` and `bilstm_layers: 1` under `model:` in `configs/base.yaml`.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `...python.exe -m pytest tests/test_bilstm.py -q`
Expected: all tests pass.

- [ ] **Step 5: Commit (conditional)**

```bash
git add src/deitnetra/config.py src/deitnetra/model/model.py configs/base.yaml tests/test_bilstm.py
git commit -m "feat: wire opt-in BiLSTM into the model"
```

---

### Task 3: State-dict unwrap helper and Netra decoder mapping

**Files:**
- Modify: `src/deitnetra/train/weights.py`
- Test: `tests/test_netra_weights.py`

**Interfaces:**
- Produces: `_unwrap_state_dict(state) -> dict` handling raw state dicts and `{"model_state_dict": ...}` / `{"model": ...}`.
- Produces: `load_decoder_weights(model, path, log) -> int` that loads all 40 Netra decoder tensors.

- [ ] **Step 1: Write the failing tests**

```python
import torch
from deitnetra.config import ModelConfig
from deitnetra.model.model import DeiTNetraOCR
from deitnetra.train.weights import load_decoder_weights


def _netra_decoder_keys(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith("decoder.tok_emb."):
            out["dec.tok_emb." + k.split("decoder.tok_emb.", 1)[1]] = v
        elif k == "decoder.pos_emb":
            out["dec.pos_emb"] = v
        elif k.startswith("decoder.out_proj."):
            out["dec.out_proj." + k.split("decoder.out_proj.", 1)[1]] = v
        elif k.startswith("decoder.decoder."):
            out["dec.decoder." + k.split("decoder.decoder.", 1)[1]] = v
    return out


def test_decoder_hf_mapping_loads_all_40(tmp_path):
    src = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    fake = _netra_decoder_keys(src.state_dict())
    assert len(fake) == 40
    path = tmp_path / "netra.pth"
    torch.save({"model_state_dict": fake}, path)

    dst = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    n = load_decoder_weights(dst, path, print)
    assert n == 40
    for k, v in src.state_dict().items():
        if k.startswith("decoder"):
            assert torch.equal(v, dst.state_dict()[k])
```

- [ ] **Step 2: Run the test and confirm it fails**

Run: `...python.exe -m pytest tests/test_netra_weights.py -q`
Expected: FAIL (no keys matched / `SystemExit`).

- [ ] **Step 3: Implement**

- Add `_unwrap_state_dict(state)` that returns `state["model_state_dict"]` or `state["model"]` when present, else `state`.
- Use it in `load_encoder_weights`, `load_decoder_weights`, and (Task 4) `load_bilstm_weights`.
- Prepend the HF names to the `load_decoder_weights` mapping:
  `("dec.tok_emb.weight", "decoder.tok_emb.weight")`, `("dec.pos_emb", "decoder.pos_emb")`,
  `("dec.out_proj.weight/bias", "decoder.out_proj.weight/bias")`, and
  `("dec.decoder.layers.{i}.<module>.<param>", "decoder.decoder.layers.{i}.<module>.<param>")`
  for `self_attn`, `multihead_attn`, `linear1`, `linear2`, `norm1`, `norm2`, `norm3`.
- Keep the legacy entries below the HF entries so older checkpoints still work.

- [ ] **Step 4: Run the test and confirm it passes**

Run: `...python.exe -m pytest tests/test_netra_weights.py -q`
Expected: PASS, `n == 40`.

- [ ] **Step 5: Commit (conditional)**

```bash
git add src/deitnetra/train/weights.py tests/test_netra_weights.py
git commit -m "fix: map Netra-format decoder weights"
```

---

### Task 4: BiLSTM warm-start loader

**Files:**
- Modify: `src/deitnetra/train/weights.py`
- Test: `tests/test_netra_weights.py`

**Interfaces:**
- Consumes: `_unwrap_state_dict` from Task 3.
- Produces: `load_bilstm_weights(model, path, log) -> int`.

- [ ] **Step 1: Write the failing tests**

```python
from deitnetra.train.weights import load_bilstm_weights


def test_bilstm_loads_all_8(tmp_path):
    m = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                 layer_scale_init=0.0))
    fake = {"context_bilstm." + k.split("encoder_bilstm.lstm.", 1)[1]: v.clone()
            for k, v in m.state_dict().items()
            if k.startswith("encoder_bilstm.lstm.")}
    assert len(fake) == 8
    path = tmp_path / "netra.pth"
    torch.save({"model_state_dict": fake}, path)

    dst = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                   layer_scale_init=0.0))
    n = load_bilstm_weights(dst, path, print)
    assert n == 8
    for k, v in dst.state_dict().items():
        if k.startswith("encoder_bilstm.lstm."):
            assert torch.equal(v, fake["context_bilstm." + k.split("encoder_bilstm.lstm.", 1)[1]])


def test_bilstm_loader_fails_loudly(tmp_path):
    path = tmp_path / "bad.pth"
    torch.save({"model_state_dict": {"nope": torch.zeros(1)}}, path)
    m = DeiTNetraOCR(ModelConfig(vocab_size=50, use_bilstm=True,
                                 layer_scale_init=0.0))
    import pytest
    with pytest.raises(SystemExit):
        load_bilstm_weights(m, path, print)
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `...python.exe -m pytest tests/test_netra_weights.py -q`
Expected: FAIL with `ImportError`/`AttributeError` for `load_bilstm_weights`.

- [ ] **Step 3: Implement `load_bilstm_weights`**

- Unwrap with `_unwrap_state_dict`.
- Map each `context_bilstm.<suffix>` → `encoder_bilstm.lstm.<suffix>` when the target exists and shapes match.
- Apply `remap_for_model`, `model.load_state_dict(remap, strict=False)`.
- Return the number loaded; raise `SystemExit` with a clear message when zero.
- Log the same style as the other loaders.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `...python.exe -m pytest tests/test_netra_weights.py -q`
Expected: PASS.

- [ ] **Step 5: Commit (conditional)**

```bash
git add src/deitnetra/train/weights.py tests/test_netra_weights.py
git commit -m "feat: load Netra BiLSTM weights"
```

---

### Task 5: Distilled DeiT encoder seed excludes CLS/DIST

**Files:**
- Modify: `src/deitnetra/train/weights.py` (`load_encoder_weights`)
- Test: `tests/test_netra_weights.py`

**Interfaces:**
- Consumes: `_unwrap_state_dict` from Task 3.
- Produces: `load_encoder_weights` accepts both distilled and non-distilled timm checkpoints and returns `50` loaded tensors.

- [ ] **Step 1: Write the failing test**

```python
from deitnetra.train.weights import load_encoder_weights


def test_distilled_deit_loads_50_and_ignores_tokens(tmp_path):
    m = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    fake = {}
    for i in range(6):
        p = f"encoder.layers.layers.{i}."
        b = f"blocks.{i}."
        fake[b + "attn.qkv.weight"] = m.state_dict()[p + "self_attn.in_proj_weight"].clone()
        fake[b + "attn.qkv.bias"] = m.state_dict()[p + "self_attn.in_proj_bias"].clone()
        fake[b + "attn.proj.weight"] = m.state_dict()[p + "self_attn.out_proj.weight"].clone()
        fake[b + "attn.proj.bias"] = m.state_dict()[p + "self_attn.out_proj.bias"].clone()
        fake[b + "norm1.weight"] = m.state_dict()[p + "norm1.weight"].clone()
        fake[b + "norm1.bias"] = m.state_dict()[p + "norm1.bias"].clone()
        fake[b + "norm2.weight"] = m.state_dict()[p + "norm2.weight"].clone()
        fake[b + "norm2.bias"] = m.state_dict()[p + "norm2.bias"].clone()
    fake["norm.weight"] = m.state_dict()["encoder.final_norm.weight"].clone()
    fake["norm.bias"] = m.state_dict()["encoder.final_norm.bias"].clone()
    fake["cls_token"] = torch.zeros(1, 1, 384)
    fake["dist_token"] = torch.zeros(1, 1, 384)
    fake["pos_embed"] = torch.zeros(1, 197, 384)
    fake["head.weight"] = torch.zeros(1000, 384)
    fake["head.bias"] = torch.zeros(1000)
    fake["head_dist.weight"] = torch.zeros(1000, 384)
    fake["head_dist.bias"] = torch.zeros(1000)

    path = tmp_path / "deit_distilled.pth"
    torch.save(fake, path)
    dst = DeiTNetraOCR(ModelConfig(vocab_size=50, layer_scale_init=0.0))
    n = load_encoder_weights(dst, path, print)
    assert n == 50
    assert not any("cls" in k or "dist" in k for k in dst.state_dict())
```

- [ ] **Step 2: Run the test and confirm it fails**

Run: `...python.exe -m pytest tests/test_netra_weights.py -q`
Expected: FAIL if the loader counts extra tensors or crashes on `head_dist`.

- [ ] **Step 3: Implement**

- Use `_unwrap_state_dict`.
- In `load_encoder_weights`, detect `"dist_token" in state` and log `"distilled DeiT checkpoint"`; the mapping already ignores tokens/heads.
- Ensure the function only returns block + final-norm tensors (50).

- [ ] **Step 4: Run the test and confirm it passes**

Run: `...python.exe -m pytest tests/test_netra_weights.py -q`
Expected: PASS, `n == 50`.

- [ ] **Step 5: Commit (conditional)**

```bash
git add src/deitnetra/train/weights.py tests/test_netra_weights.py
git commit -m "feat: seed encoder from distilled DeiT and drop CLS/DIST"
```

---

### Task 6: CLI flags, docs, and end-to-end smoke

**Files:**
- Modify: `src/deitnetra/cli/train.py`
- Modify: `README.md`
- Test: `tests/test_cli_flags.py`

**Interfaces:**
- Consumes: `load_encoder_weights`, `load_decoder_weights`, `load_bilstm_weights`.
- Produces: `--bilstm`, `--init-bilstm PATH`, `--init-netra PATH` flags; `--init-encoder` documented for the distilled checkpoint.

- [ ] **Step 1: Write the failing test**

```python
import sys
from deitnetra.cli.train import parse_args


def test_cli_flags(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "prog", "--train-manifest", "x", "--dev-manifest", "y",
        "--bilstm", "--init-netra", "ck.pth", "--init-encoder", "deit.pth",
    ])
    a = parse_args()
    assert a.bilstm is True
    assert a.init_netra == "ck.pth"
    assert a.init_encoder == "deit.pth"
    assert a.init_bilstm is None
```

- [ ] **Step 2: Run the test and confirm it fails**

Run: `...python.exe -m pytest tests/test_cli_flags.py -q`
Expected: FAIL with unrecognized arguments.

- [ ] **Step 3: Implement**

- Add the three flags to `parse_args`.
- In `main`, `config.model.use_bilstm = args.bilstm or config.model.use_bilstm`.
- After model creation, call `load_encoder_weights` when `--init-encoder` is set.
- If `--init-netra` is set, call `load_decoder_weights` and `load_bilstm_weights` with it; otherwise honour `--init-decoder` / `--init-bilstm` individually.
- Update `README.md`: distilled DeiT-Small seed, `--init-netra`, `--bilstm`.

- [ ] **Step 4: Run the focused test and the full suite**

Run: `...python.exe -m pytest tests -q`
Expected: all pass.

- [ ] **Step 5: Run the end-to-end smoke**

```powershell
cd C:\Users\soeng\Documents\Projects\DeiTNetraOCR
$env:PYTHONPATH='src'
& 'C:\Users\soeng\Documents\Projects\CrPuOCR\.venv\Scripts\python.exe' -m deitnetra.cli.train `
  --config configs/base.yaml `
  --train-manifest data/test_manifest.tsv --dev-manifest data/test_manifest.tsv `
  --epochs 1 --max-steps 1 --batch-tokens 2048 --max-images 4 --device cpu `
  --bilstm --out-dir artifacts/bilstm_run
```

Expected: exit 0, a `gate:` line, and `artifacts/bilstm_run/last.pth` exists.

- [ ] **Step 6: Commit (conditional)**

```bash
git add src/deitnetra/cli/train.py README.md tests/test_cli_flags.py
git commit -m "feat: expose BiLSTM and Netra seed flags"
```

---

## Self-Review

- **Spec coverage:** component (T1), wiring/flatten/params/checkpoint (T2), decoder mapping (T3), BiLSTM warm start (T4), distilled encoder/no CLS-DIST (T5), CLI/docs/smoke (T6). Gaps: none.
- **Step scan:** each step has a single checkable action; no TBD.
- **Type consistency:** `BidirectionalContext(width, layers, dropout)`, `_unwrap_state_dict(state)`, `load_bilstm_weights(model, path, log)` consistently named across tasks.
- **Review Focus:** empty mask (T1), odd width (T1), missing keys (T3/T4), flag-off invariance (T2), lengths device (T1 implementation).
