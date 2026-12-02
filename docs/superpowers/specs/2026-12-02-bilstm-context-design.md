# BiLSTM context smoother — design spec

Date: 2026-12-02
Status: awaiting review
Scope: Phase 1 of a two-phase alignment with Netra OCR (Phase 2 = Netra cluster vocab + KCC tokenizer, separate spec)

## 1. Context

The model is a DeiT-style transformer encoder (6 layers, d=384) feeding a
Netra-compatible transformer decoder (2 layers, d=384). Netra's own encoder is
different: SE-CNN + 2-layer transformer, then a **one-layer bidirectional LSTM**
that smooths contexts across chunk seams before the decoder.

This project does not chunk lines, so there are no seams. The BiLSTM is still
useful as a bidirectional sequence mixer between the encoder and decoder, and it
is the smallest step toward Netra parity. It must be opt-in so existing runs,
checkpoints, and baseline numbers remain valid.

Source verified against Netra's training model
(`training/netra_ocr_train/model/model.py`):

```python
self.context_bilstm = nn.LSTM(
    input_size=emb_dim,
    hidden_size=emb_dim // 2,   # 2 * (emb_dim/2) = emb_dim out
    num_layers=1,
    batch_first=True,
    bidirectional=True,
)
...
memory = memory + pos_emb
self.context_bilstm.flatten_parameters()
memory, _ = self.context_bilstm(memory)
logits = self.dec(tgt_tokens, memory, memory_key_padding_mask)
```

Netra applies it after merging chunks and adding the global positional
embedding, immediately before the decoder. It does **not** pack padded
sequences; padding is zero and only masked in decoder cross-attention.

## 2. Goals

- Add a one-layer bidirectional LSTM between the encoder memory adapter
  (`mem_proj`) and the decoder, matching Netra's dimensions and position.
- Keep it disabled by default; enabling it must not require editing code.
- Make padding handling correct (packed sequences) so padded positions cannot
  influence real positions.
- Load the decoder and the BiLSTM from the same published Netra checkpoint.
- Feed the BiLSTM one flattened token sequence per line, as Netra does.
- Seed the encoder from the distilled DeiT-Small checkpoint
  (`deit_small_distilled_patch16_224`) and exclude its `cls_token`,
  `dist_token`, `pos_embed`, `head`, and `head_dist` tensors.
- Preserve old checkpoint loading; add new BiLSTM parameters cleanly.

## 3. Non-goals

- No chunking, SE-CNN backbone, or global positional embedding (Phase 2+).
- Seeding the encoder from Netra's SE-CNN is out of scope; the optional decoder
  and BiLSTM warm starts are in scope (§4.5–4.6).
- No class/distillation token enters our sequence: the DeiT checkpoint's
  `cls_token`/`dist_token` are excluded at load, and the encoder keeps its
  patch-only token sequence.
- No tokenizer/vocab changes (Phase 2).
- No change to the encoder's LayerScale wrapping.

## 4. Design

### 4.1 Component: `src/deitnetra/model/context.py`

`BidirectionalContext(width: int, layers: int = 1, dropout: float = 0.0)`

```python
class BidirectionalContext(nn.Module):
    def __init__(self, width, layers=1, dropout=0.0):
        super().__init__()
        if width % 2:
            raise ValueError(f"BiLSTM width must be even, got {width}")
        self.lstm = nn.LSTM(
            input_size=width,
            hidden_size=width // 2,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )

    def forward(self, x, padding_mask=None):
        # x: (B, S, width); padding_mask: (B, S) bool, True = padding
        if padding_mask is None or not bool(padding_mask.any()):
            return self.lstm(x)[0]
        lengths = (~padding_mask).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(
            x.contiguous(), lengths, batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return out
```

Behavior:
- Output width equals input width (`width // 2` per direction).
- `layers > 1` applies dropout between layers; `layers == 1` forces dropout 0
  (avoids PyTorch's single-layer dropout warning).
- With packing, padded positions come back as zeros; the decoder already masks
  them via `memory_key_padding_mask`.
- Degenerate all-padding rows clamp length to 1 so packing never raises; such
  rows do not occur because every image has at least one token.

### 4.2 Wiring: `src/deitnetra/model/model.py`

Order: `patchify → pos → encoder → mem_proj → BiLSTM → decoder`.

- `__init__`, after the `mem_proj` block:
  ```python
  self.encoder_bilstm = (
      BidirectionalContext(config.d_model, config.bilstm_layers, config.dropout)
      if config.use_bilstm else None
  )
  ```
- `encode_batch`, after `mem_proj`:
  ```python
  if self.encoder_bilstm is not None:
      memory = self.encoder_bilstm(memory, mask)
  ```
- `memory_key_padding_mask` (`mask`) is unchanged and still returned.
- `encode_image` is a pre-encoder helper; it is intentionally untouched.
- `forward`, `greedy_decode`, and `collapse_report` all flow through
  `encode_batch`, so they automatically include the BiLSTM.

### 4.3 Config

`ModelConfig` gains:
- `use_bilstm: bool = False`
- `bilstm_layers: int = 1`

`configs/base.yaml` gains the same two keys under `model:` with default values
`false` / `1`.

`cli/train.py` gains `--bilstm` (`store_true`), applied as
`config.model.use_bilstm = True`.

Default off preserves existing model output and checkpoints.

### 4.4 Checkpoints and parameters

- New state keys: `encoder_bilstm.lstm.weight_ih_l0`, `weight_hh_l0`,
  `bias_ih_l0`, `bias_hh_l0`, and the `_reverse` variants.
- `save_checkpoint` serializes them automatically.
- `load_checkpoint` filters to keys present in the model (`strict=False`), so
  old checkpoints load with the BiLSTM randomly initialized; new checkpoints
  round-trip.
- `remap_for_model` only rewrites `encoder.layers.layers.*` and
  `decoder.decoder.layers.*`; BiLSTM keys are unaffected.
- Parameters at `d_model=384`, 1 layer: `4*192*384 + 4*192*192 + 2*(4*192) =
  887,808` (PyTorch stores two bias vectors per direction). Total becomes
  17,737,141 without LayerScale (16,849,333 baseline), or 17,740,213 with
  LayerScale 0.01.
- The CLI optimizer groups by name: `encoder_bilstm.*` contains no "decoder",
  so it joins the pixel/base-LR group. This matches Netra (BiLSTM trained at
  base LR) and is documented in the spec.

### 4.5 Optional Netra BiLSTM warm start

The published PyTorch checkpoint
`Netra-Lab/Netra-OCR/pytorch/khmerocr_cluster_ar.pth` (76.8 MB, top-level
`model_state_dict`) contains the BiLSTM with shapes identical to ours:

| key | shape |
|---|---|
| `context_bilstm.weight_ih_l0` | `(768, 384)` |
| `context_bilstm.weight_hh_l0` | `(768, 192)` |
| `context_bilstm.bias_ih_l0` | `(768,)` |
| `context_bilstm.bias_hh_l0` | `(768,)` |
| `..._reverse` | same as above |

Add `load_bilstm_weights(model, path, log) -> int` to `train/weights.py`:
- load with `torch.load(path, map_location="cpu", weights_only=True)`;
- unwrap `model_state_dict` or `model` (Netra uses the former);
- map `context_bilstm.<suffix>` → `encoder_bilstm.lstm.<suffix>`;
- copy only when the target key exists and shapes match;
- raise `SystemExit` when nothing matched, like the other loaders.

Add `--init-bilstm PATH` to `cli/train.py`, applied after model creation.

Caveat: this is a warm start, not a semantic drop-in. Netra trained the LSTM
on SE-CNN + 2-layer-encoder chunk-merged tokens with a global positional
embedding; ours sits after a 6-layer DeiT encoder and `mem_proj`. Dimensions
match, the feature space does not. Fine-tuning is expected, and loading the
matching Netra decoder (`--init-decoder` from the same checkpoint) alongside it
is more coherent than loading the BiLSTM alone.

Licence: Netra's code is MIT, but the Hugging Face model card marks the weights
`license: other` (mixed), and the recognition weights were trained partly on
KhmerSynthetic1M (research-only). Check before commercial use.

### 4.6 Decoder warm start from the same checkpoint

The same `khmerocr_cluster_ar.pth` stores the decoder under `dec.*` (40 tensors,
all shapes identical to ours):

| Netra key | ours | shape |
|---|---|---|
| `dec.tok_emb.weight` | `decoder.tok_emb.weight` | `(2101, 384)` |
| `dec.pos_emb` | `decoder.pos_emb` | `(512, 384)` |
| `dec.out_proj.weight` / `.bias` | `decoder.out_proj.*` | `(2101, 384)` / `(2101,)` |
| `dec.decoder.layers.{i}.self_attn.*` | `decoder.decoder.layers.{i}.self_attn.*` | as ours |
| `dec.decoder.layers.{i}.multihead_attn.*` | `decoder.decoder.layers.{i}.multihead_attn.*` | as ours |
| `dec.decoder.layers.{i}.linear1/linear2.*` | `decoder.decoder.layers.{i}.linear1/linear2.*` | `(1536,384)` / `(384,1536)` |
| `dec.decoder.layers.{i}.norm1/2/3.*` | `decoder.decoder.layers.{i}.norm1/2/3.*` | `(384,)` |

Update `load_decoder_weights` to these names, keeping the legacy
`dec.emb.*` / `dec.proj.*` / `dec.layers.*.ffn.*` aliases as fallbacks for older
checkpoints. The checkpoint has no final decoder norm and neither do we, so the
inert `dec.final_norm` entries stay harmless. The test asserts all 40 tensors
load.

Add `--init-netra PATH` to `cli/train.py`: one flag that calls
`load_decoder_weights` and `load_bilstm_weights` from the same file. Keep the
individual `--init-decoder` / `--init-bilstm` flags.

### 4.7 Input flattening and CLS/DIST

Netra flattens each sample's chunk tokens with `reshape(-1, feature_dim)` before
merging and padding. Our tokenizer already emits `(B, h_tok*w_tok, d)`
(`patchify.forward_with_grid`: `feats.flatten(2).transpose(1, 2)`), and the
encoder preserves it. Before the BiLSTM, add an explicit no-op
`memory = memory.reshape(memory.size(0), -1, memory.size(-1))` so the contract is
visible and future 4-D changes cannot silently break it. The BiLSTM therefore
receives one sequence per line, `(B, S, d)`, which is exactly the merged
representation Netra passes to its LSTM.

The model adds no class or distillation token: there are no `cls_token` /
`dist_token` parameters and the sequence length is the pure patch count. The
DeiT encoder loader also ignores those checkpoint tensors (it maps only blocks
and the final norm). Tests lock both facts in.

The encoder seed switches to the timm distilled DeiT-Small checkpoint
(`deit_small_distilled_patch16_224`). Relative to the non-distilled checkpoint
it adds `cls_token`, `dist_token`, a 197-entry `pos_embed` (196 patches + 2
tokens), `head`, and `head_dist` on top of the 12 blocks.
`load_encoder_weights` copies only the first 6 blocks' attention/norm tensors
and the final norm (50 tensors); the token embeddings, positional table, patch
embedding, and both heads are deliberately excluded. Because our encoder is
`NativeResEncoder` (weights are copied; DeiT's `forward` is never run), the two
tokens are never emitted. The non-distilled checkpoint stays supported and
loads the same 50 tensors; `dist_token` presence is detected and logged.

### 4.8 Data flow

`images → patchify → +pos → encoder → mem_proj → flatten → BiLSTM(packed) → decoder`.
The collapse gate's `memory_cos` now measures post-BiLSTM memory, which is the
memory the decoder actually sees.

## 5. Testing

New `tests/test_bilstm.py` (pytest, run with the CrPuOCR venv):

1. **Shape**: `(B,S,384) → (B,S,384)`.
2. **Padding invariance**: identical valid tokens with different trailing
   padding produce identical outputs on valid positions.
3. **Flag off**: `model.encoder_bilstm is None`; no `encoder_bilstm.*` keys;
   parameter count unchanged from the pre-change baseline.
4. **Flag on**: parameter increase exactly 887,808 at `d_model=384`,
   `layer_scale_init=0.0`; at least one forward/backward yields non-None BiLSTM
   gradients.
5. **Checkpoint roundtrip**: save with BiLSTM on, load into a fresh model with
   BiLSTM on; all BiLSTM weights match.
6. **Single-layer dropout**: constructing with `layers=1, dropout=0.1` does not
   emit PyTorch's dropout warning.
7. **BiLSTM warm start**: a synthetic
   `{"model_state_dict": {"context_bilstm.*": ...}}` loads all 8 tensors into
   `encoder_bilstm.lstm.*`, and each matches the source tensor.
8. **Decoder warm start**: a synthetic HF-style `dec.*` state dict (built by
   renaming our decoder's weights) loads all 40 tensors via
   `load_decoder_weights`, and each matches.
9. **Flatten contract**: `encode_batch` returns `(B, h_tok*w_tok, d)`; the
   BiLSTM input is rank 3 and the sequence length equals the patch count
   (no `+1`/`+2` token).
10. **No CLS/DIST**: the model state dict has no `cls_token`/`dist_token`
    entries, and a synthetic DeiT checkpoint containing them loads without
    creating them.
11. **Distilled DeiT seed**: a synthetic timm-distilled state dict (blocks +
    `cls_token`/`dist_token`/`pos_embed`/`head`/`head_dist`) loads exactly 50
    tensors, creates no cls/dist parameters, and leaves the encoder sequence
    length equal to the patch count.

Focused command:

```powershell
cd C:\Users\soeng\Documents\Projects\DeiTNetraOCR
$env:PYTHONPATH='src'
& 'C:\Users\soeng\Documents\Projects\CrPuOCR\.venv\Scripts\python.exe' -m pytest tests/test_bilstm.py -q
```

Acceptance also requires the full `tests/` suite to pass and a one-step CPU
smoke run with `--bilstm` that prints the gate line and saves a checkpoint.

## 6. Risks and expectations

- **Sequential cost**: the LSTM runs over up to 2,048 tokens. Report the
  smoke-step time delta; do not hide the slowdown.
- **Accuracy is uncertain**: the 6-layer encoder already mixes tokens globally,
  so gains may be small. Judge by `memory_cos` and CER, not loss alone.
- **Packing deviates from Netra**: Netra feeds padded zeros through the LSTM.
  Packing is more correct; note the difference for anyone comparing numbers.
- **No LayerScale** around the BiLSTM (Netra has none).
- **Decoder/encoder feature mismatch**: the Netra decoder was trained on
  SE-CNN/2-layer-encoder memory; ours is DeiT memory. Loading it is a warm
  start, not a guarantee of accuracy — fine-tune and compare CER.

## 7. Acceptance criteria

- `use_bilstm=False` reproduces current behavior exactly (same params, no new
  keys).
- `--bilstm` enables the module and adds exactly 887,808 params at d=384.
- Optional `--init-bilstm` loads all 8 Netra BiLSTM tensors, or fails loudly
  when none match.
- `--init-netra` loads the 40 decoder tensors and the 8 BiLSTM tensors from one
  checkpoint.
- `--init-encoder` accepts the distilled DeiT-Small checkpoint and loads only
  the 50 block/norm tensors; `[CLS]`/`[DIST]` never appear in the model.
- Encoder sequence length equals the patch count; no CLS/DIST parameters exist.
- Packed masking is proven by the padding-invariance test.
- Old checkpoints still load; new checkpoints round-trip.
- `pytest tests -q` passes; smoke training with `--bilstm` succeeds.
