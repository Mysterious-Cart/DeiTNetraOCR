# DeiTNetraOCR

A clean, standalone implementation of the DeiT-encoder + Netra-decoder Khmer OCR architecture.

## Architecture

| Component | Description | Parameters |
|-----------|-------------|------------|
| Encoder | DeiT-Small style transformer (pre-LN) | 8,285,184 |
| Decoder | Netra-compatible autoregressive transformer | 6,545,461 |
| Total | - | **16,849,333** |

### Key Features

- **Native resolution processing**: No resizing or chunking, preserving thin strokes
- **Width-only adaptive downsampling**: Learned strided convolutions preserve vertical structure
- **Differential LR groups**: Separate learning rates for encoder, decoder, and cross-attention
- **Knowledge distillation**: Sparse top-K KL loss with temperature scaling
- **Token-budget batching**: Batches sized by attention cost, not image count

## Quick Start

```bash
# Installation
pip install -r requirements.txt

# Training (CPU-only for verification)
python -m deitnetra.cli.train \
    --train-manifest data/train.tsv \
    --dev-manifest data/dev.tsv \
    --epochs 1 \
    --batch-tokens 2048 \
    --max-images 4 \
    --enc-d-model 384 \
    --device cpu \
    --max-steps 2
```

## Verification

### 1. Import Test
```bash
cd C:/Users/soeng/Documents/Projects/DeiTNetraOCR
PYTHONPATH=src python -c "import deitnetra; print('Import successful')"
```
**Output**: `Import successful`

### 2. Parameter Count
```bash
cd C:/Users/soeng/Documents/Projects/CrPuOCR
.venv/Scripts/python.exe -c "import sys; sys.path.insert(0, '../DeiTNetraOCR/src'); from deitnetra.model.model import DeiTNetraOCR; from deitnetra.config import ModelConfig; model = DeiTNetraOCR(ModelConfig()); print(f'Parameter count: {sum(p.numel() for p in model.parameters())}')"
```
**Output**: `Parameter count: 16849333`

### 3. Forward Pass Test
```bash
cd C:/Users/soeng/Documents/Projects/CrPuOCR
.venv/Scripts/python.exe -c "
import sys; sys.path.insert(0, '../DeiTNetraOCR/src')
from deitnetra.model.model import DeiTNetraOCR
from deitnetra.config import ModelConfig
import torch

# Create model
model = DeiTNetraOCR(ModelConfig())

# Create synthetic batch of 3 fake images of different widths
images = [torch.randn(1, 48, 128), torch.randn(1, 48, 256), torch.randn(1, 48, 192)]
labels = torch.randint(0, 2101, (3, 50))
label_lengths = torch.randint(10, 50, (3,))

# Forward pass
with torch.no_grad():
    logits = model(images, labels, label_lengths)
    print(f'Output shape: {logits.shape}')
    print('Forward pass successful!')

# Test greedy decode
with torch.no_grad():
    decoded = model.greedy_decode(images[0])
    print(f'Greedy decode returned {len(decoded)} tokens')
    print('Greedy decode successful!')
"
```
**Output**:
```
Output shape: torch.Size([3, 49, 2101])
Forward pass successful!
Greedy decode returned 512 tokens
Greedy decode successful!
```

### 4. Training Run Test
```bash
cd C:/Users/soeng/Documents/Projects/DeiTNetraOCR
PYTHONPATH=src ../CrPuOCR/.venv/Scripts/python.exe -m deitnetra.cli.train \
    --train-manifest data/test_manifest.tsv \
    --dev-manifest data/test_manifest.tsv \
    --epochs 1 \
    --batch-tokens 2048 \
    --max-images 4 \
    --enc-d-model 384 \
    --device cpu \
    --max-steps 2 \
    --out-dir artifacts/test_run
```
**Output**:
```
Training on cpu, bf16=False
Loading data...
Creating model...
Model has 16,849,333 parameters
Creating data loaders...
Creating optimizer...
Starting training...
Epoch 1/1, lr=5.00e-04
  Train loss: 7.0983 (43 targets)
  Dev CER (teacher-forced): 1.0000
  Dev CER (greedy): 0.0000
  Time: 0.6s
Training complete. Best CER: 1.0000
```

## Project Structure

```
src/deitnetra/
    model/          # Encoder, decoder, and full model
    data/           # Data loading and preprocessing
    distill/        # Knowledge distillation components
    train/          # Training loop and utilities
    cli/            # Command-line interfaces
```

## Design Principles

1. **No monoliths**: One module per job, files under 300 lines
2. **Root-relative paths**: Entire project folder is movable
3. **Type hints & docs**: Clear interfaces with explanations
4. **Preserved behaviors**: Exact match to proven CrPuOCR implementation

## Why This Exists

This project extracts the core OCR architecture from a complex research codebase into a clean, production-ready package. The combined DeiT-Netra architecture has proven effective for Khmer text recognition, particularly in handling coeng subscripts and preserving fine stroke details.

---

## The collapse gate (read this before trusting any CER number)

The encoder in this architecture has a failure mode that **CER cannot detect**: it can
map every image patch to the same vector, in which case the decoder's cross-attention is
forced to be uniform, sees only the average of the memory, and can never localise a
character. Such a model still improves CER slowly, because it learns a language prior.

Measured on the reference model, layer by layer (pairwise cosine between patches):

| stage | cosine | norm |
|---|---|---|
| patch + position | 0.6336 | 3.94 |
| after encoder layer 0 | 0.9977 | 87.9 |
| final memory | **1.0000** | 33.1 |

Collapse is complete by the end of layer 0 and is present **at random initialisation**,
before any training. `layer_scale_init=0.01` is what stops it.

Every epoch now logs:

```
gate: memory_cos=0.7137 xattn_entropy=0.9985 xattn_step_cos=0.9885 tokens=217 gamma_mean=0.0100
```

| metric | healthy | meaning |
|---|---|---|
| `memory_cos` | < 0.9 | 1.0 = every patch identical |
| `xattn_entropy` | < 0.9 | 1.0 = decoder attends everywhere equally |
| `xattn_step_cos` | < 0.95 | 1.0 = attention frozen across decode steps |

Treat the gate as the promotion criterion. A run whose gate fails is not making
progress, whatever its loss curve says.

## Differential learning rates

`--decoder-lr-scale` and `--xattn-lr-scale` multiply the base LR for the decoder and
cross-attention groups. A **warm-started** decoder wants a small scale (protect its prior);
a **freshly initialised** decoder wants a large one. The groups store `lr_scale`
explicitly — without that key the per-epoch schedule flattens every group back to the
base LR on epoch 1 and differential LR silently stops existing.

```bash
python -m deitnetra.cli.train \
  --config configs/base.yaml --train-manifest ... --dev-manifest ... \
  --lr 5e-5 --decoder-lr-scale 8.0 --xattn-lr-scale 1.0 \
  --layer-scale-init 0.01 --stem-layers 3 --max-tokens-per-line 256
```

gives `pixel 5e-5 · decoder 4e-4 · cross-attn 4e-4`.

`--stem-layers 3` replaces the single strided patch conv with a 3-layer 3×3 conv stem
(96→192→384, +807,360 params). That is the CNN inductive bias — locality, weight sharing,
composed receptive fields — applied *before* attention.

## Launcher notebook

`notebooks/launch.ipynb` drives everything: edit one `HP` dict, and it writes the YAML
config, builds the command, runs training as a subprocess and **streams every log line
into the notebook, timestamped**. Gate lines are highlighted; failures are flagged; the
gate cell parses the log into a PASS/FAIL table.

The notebook never imports torch, so any Python 3 kernel works — training runs in the
interpreter set in cell 1. A `RUN_FULL` switch guards the real run so *Run All* cannot
accidentally start a multi-hour job; the smoke cell (CPU, 2 steps, 5 lines) finishes in
about 8 seconds.

## Netra warm start

The CLI now wires the pretrained seeds:

```bash
python -m deitnetra.cli.train ... \
  --init-encoder deit_small_distilled_patch16_224.pth \
  --init-netra khmerocr_cluster_ar.pth \
  --bilstm
```

- `--init-encoder` seeds the encoder from a DeiT-Small checkpoint: the first 6 blocks
  (attention **and** MLP), the final norm, and the patch stem — 76 tensors, essentially
  100% of the encoder. The stem is adapted, not dropped: DeiT's `3x16x16` RGB kernel is
  averaged over colour and folded \(2\\times2\) into our `1x8x8` grayscale kernel, so the
  pretrained low-level filters survive at 8×8 patch resolution. DeiT's MLP is 1536 wide
  and ours is 1024, so the extra hidden units are cropped (the pretrained subspace is kept).
  `cls_token`, `dist_token`, `pos_embed`, and the classification heads are excluded.
- `--init-encoder-layer-scale 1.0` — the configured `layer_scale_init: 0.01` is an
  anti-collapse value for training **from scratch**; it makes each block contribute only
  1% of its output, which would damp the pretrained weights to nothing. Pass `1.0` to run
  the seeded blocks at full transfer strength (standard for fine-tuning a pretrained ViT),
  or a smaller value to keep some damping. Omit it to keep the configured init.
- `--init-netra` loads the 40 decoder tensors and the 8 BiLSTM tensors from the same
  Netra checkpoint.
- `--bilstm` enables the one-layer bidirectional context smoother.

## Tokenizer

Labels use Netra's 2,101-token cluster vocabulary
(`data/netra/char2idx_cluster.json`): Khmer is segmented into Khmer Character
Clusters (KCC), Latin/digits per character. `decode` applies Netra's
`clean_text` by default; pass `clean=False` for raw output. Do not edit the
vocab — the ids must match the warm-started Netra decoder.

## Live dashboard, checkpoints, and resume

Every epoch writes `epoch_XXXX.pth` plus `last.pth`/`best.pth`, a structured
`logs/events.jsonl`, a human `logs/train.log`, and (by default) attention
heatmaps/overlays under `attention/`.

```bash
# Resume the last checkpoint in the run directory
python -m deitnetra.cli.train ... --resume auto

# The dashboard starts automatically at http://127.0.0.1:8765/
# Disable it for CI/headless runs:
python -m deitnetra.cli.train ... --no-dashboard
# Or serve an existing run separately:
python -m deitnetra.cli.dashboard --run-dir artifacts/run
```

`--no-diagnostics` skips attention/encoder capture; `--diag-samples N` controls
how many dev lines are rendered per epoch.

### Training controls

The dashboard talks to the trainer through `<run_dir>/control.json`; the trainer
polls it between steps, so nothing is changed live inside the model.

- **Pause / Resume** — halts and continues the step loop in the same process.
- **Stop** — saves `last.pth` and exits. The dashboard keeps serving the stopped
  run from a detached process instead of dying with the trainer.
- **Restart (wipe & retrain)** — deletes everything in the run directory except
  `control.json`, then relaunches the same command detached **without
  `--resume`**, so training starts again at epoch 0 with the staged overrides.
  This is destructive by design: LR/freeze experiments always compare fresh
  models, never a partially trained one.
- **Learning-rate sliders** (encoder/pixel, decoder, cross-attn) and **freeze
  checkboxes** (per layer, plus encoder/decoder shortcuts) are **staged**: they
  are written to `control.json` and only take effect on the next **Restart**,
  where they are consumed once as one-shot `pending_restart` overrides before the
  optimizer is built. Frozen groups are excluded from the optimizer.
- **Reset staged** discards local edits.

`control.json` is also readable/writable by hand, so CI can script pause/stop
without a browser.

Knowledge distillation is wired end to end: precompute the teacher's sparse
top-K logits over the training manifest, then enable the KD term.

```bash
# 1. Precompute teacher top-K logits (writes meta.json + shards)
python -m deitnetra.cli.precompute --manifest data/train.tsv --out-dir artifacts/kd

# 2. Train with KD (teacher_dir must match the training manifest)
python -m deitnetra.cli.train ... \
  --kd-weight 0.5 --kd-temp 2.0 --teacher-dir artifacts/kd
```

`--eos-weight` up-weights the EOS position, and `--log-every N` controls the
step-log cadence. The config carries the same fields (`train.kd_weight`,
`train.kd_temp`, `train.eos_weight`, `train.teacher_dir`, `train.log_every`).