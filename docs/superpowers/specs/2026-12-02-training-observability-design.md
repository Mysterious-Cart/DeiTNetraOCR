# Training observability — design spec

Date: 2026-12-02
Status: awaiting review
Scope: checkpoint/resume, structured logging, live dashboard, attention and encoder diagnostics

## 1. Context

Today the trainer:

- writes `last.pth` and `best.pth` every epoch, overwriting `last.pth`;
- has no resume path (the CLI never calls `load_checkpoint`);
- logs only to stdout;
- computes a collapse gate but stores no history or artifacts;
- captures no attention or encoder diagnostics.

A long cloud run therefore cannot resume safely, cannot be watched while it
runs, and cannot be inspected after the fact. This spec adds an observability
layer without changing the model's forward contract.

## 2. Goals

- Write a durable checkpoint every epoch and resume model, optimizer, epoch,
  LR schedule, sampler, best CER, and RNG.
- Emit a machine-readable event stream plus a human log for every run.
- Serve a local, zero-dependency browser dashboard that updates in real time.
- Capture attention heatmaps/overlays and encoder diagnostics every epoch.
- Keep all behaviour opt-outable for CI/headless runs.

## 3. Non-goals

- No changes to model architecture or training math.
- No remote/multi-user dashboard, auth, or cloud upload.
- No TensorBoard/W&B integration.
- No automatic pruning of old epoch checkpoints (keep all, per decision).

## 4. Design

### 4.1 Run directory layout

```
<out_dir>/
  last.pth
  best.pth
  epoch_0001.pth, epoch_0002.pth, ...
  logs/
    events.jsonl      # one JSON object per line, flushed
    train.log         # human-readable tee
  attention/
    epoch_0001/
      sample_0_heatmap.png
      sample_0_overlay.png
      sample_0_attention.npy
      ...
```

### 4.2 Structured log — `src/deitnetra/train/runlog.py`

`RunLogger(out_dir, run_id=None)` with `event(name, **data)`, `log(message)`,
`close()`. `events.jsonl` lines carry `ts` (ISO-8601 UTC), `run_id`, `event`,
and the payload; writes are lock-protected and flushed. `train.log` receives the
same messages that go to stdout.

Event names and required payloads:

| event | payload |
|---|---|
| `run_start` | config (model/train/data/tokenizer), argv, resume path, device |
| `epoch_start` | epoch, lr per group |
| `step` | epoch, step, loss, lr, grad_norm, images, tokens, seconds |
| `epoch_end` | epoch, train_loss, cer_teacher, cer_greedy, gate metrics, encoder stats, seconds |
| `diagnostics` | epoch, attention artifact paths, encoder layer stats |
| `checkpoint` | epoch, path, is_best, best_cer |
| `status` | state (`running`/`completed`/`failed`), message |
| `error` | message, traceback |

Unknown event names are allowed; the dashboard renders known ones and shows the
raw tail.

### 4.3 Checkpoint and resume

`save_checkpoint` gains `best_cer`, `global_step`, and `rng_state` (Python,
NumPy, Torch, CUDA) alongside the existing model/optimizer/config. Every epoch
the trainer writes:

- `epoch_{epoch+1:04d}.pth`
- `last.pth` (same content)
- `best.pth` when the dev CER improves

`--resume auto|PATH` (default: none): `auto` resolves `<out_dir>/last.pth`.
`load_checkpoint` returns `epoch`, `loss`, `is_best`, `best_cer`,
`global_step`, and the saved config. The CLI starts at `epoch + 1`, restores
RNG, sets `train_loader.batch_sampler.set_epoch(start_epoch)`, and continues the
LR schedule from that epoch. A config mismatch on model shape/size raises with
the differing keys. If the resumed epoch is already at `epochs`, log and exit.

### 4.4 Dashboard — `src/deitnetra/dashboard/`

Stdlib-only `ThreadingHTTPServer` bound to `127.0.0.1` by default.

- `GET /` — self-contained HTML/JS/CSS (no CDN).
- `GET /api/state` — parsed event snapshot.
- `GET /events` — SSE stream tailing `events.jsonl` from a byte offset;
  heartbeat every 15 s; closes on server shutdown.
- `GET /artifacts/<relpath>` — files under the run directory only, with a
  resolved-path containment check; 404 otherwise.

UI panels: run status, epoch/step progress, loss and CER curves, LR groups,
grad norm, throughput, gate metrics, encoder layer norm/cosine, log tail, and
attention thumbnails linking to the PNGs. It reconnects automatically.

`cli/dashboard.py` runs it standalone (`python -m deitnetra.cli.dashboard`,
also installed as `deitnetra-dashboard`; flags `--run-dir`, `--host`, `--port`,
`--open`). `cli/train.py` starts it in a daemon thread when `--dashboard`
(default on), opens the browser unless `--no-open`, and stops it on exit.
`--no-dashboard` keeps CI/headless runs clean.

### 4.5 Attention and encoder diagnostics

`src/deitnetra/diagnostics/attention.py`:

- Run after evaluation on the first `--diag-samples` (default 3) dev images.
- Install forward pre-hooks on the decoder's cross-attention modules (reuse the
  recompute-from-q/k approach in `model/collapse.py`), taking the deepest layer.
- Greedy-decode up to a short limit (default 16 steps or EOS); average attention
  over heads and decode steps.
- Map the `S` memory tokens to the patch grid `(h_tok, w_tok)` from
  `patchify.forward_with_grid`; if truncated, use `w_tok_eff = S // h_tok`.
- Resize to the input image, normalize, colormap, and save a heatmap plus an
  alpha-blended overlay on the original line image, and the raw matrix as
  `.npy`.

`src/deitnetra/diagnostics/encoder.py`:

- Hook encoder layers and compute per-layer output mean norm and pairwise
  cosine (reuse `memory_pairwise_cosine`), plus patch-token norm/cosine.
- Return a dict merged into `epoch_end` and `diagnostics` events.

Attention capture never raises into training: failures are logged as an
`error` event and the epoch continues.

### 4.6 CLI and config

`TrainConfig` gains `dashboard: bool = True`, `dashboard_port: int = 8765`,
`dashboard_open: bool = True`, `diagnostics: bool = True`,
`diag_samples: int = 3`. CLI flags override: `--resume`, `--no-dashboard`,
`--dashboard-port`, `--no-open`, `--no-diagnostics`, `--diag-samples`.

## 5. Testing

New tests:

1. `tests/test_runlog.py` — JSONL lines parse, required fields present,
   `train.log` written, concurrent appends are whole lines.
2. `tests/test_checkpoint_resume.py` — per-epoch/last/best files; RNG captured;
   resume restores model/optimizer/epoch/best; config mismatch raises; `auto`
   resolves `last.pth`; already-complete run exits cleanly.
3. `tests/test_dashboard.py` — server on port 0; `/` 200; `/api/state` parses;
   `/events` yields an appended line; `/artifacts/../../etc` returns 404.
4. `tests/test_diagnostics.py` — attention rows sum to 1; heatmap/overlay sizes
   match the image; token→grid mapping; encoder stats keys present; capture
   failure does not raise.
5. Integration — 1-epoch smoke writes epoch/last/best, events, and attention
   PNGs; a second run with `--resume auto` starts at epoch 2; dashboard serves
   the run.

Full suite and the real-Netra-checkpoint smoke must stay green.

## 6. Risks

- **Attention extraction**: `QKNormMHA` and `nn.MultiheadAttention` differ;
  the pre-hook recompute path must handle both. Capture is diagnostic only.
- **Dashboard lifecycle**: daemon thread and SSE connections must not block
  interpreter exit; port conflicts surface as a clear log line and training
  continues.
- **Grid mapping**: truncation and padding can change `S`; clamp to the actual
  token count.
- **Disk**: keeping every epoch can be large; the user chose keep-all.
- **Headless**: auto-open is best-effort; `--no-dashboard` is the CI escape.
- **Resume determinism**: RNG state is restored, but OS/GPU nondeterminism is
  not guaranteed bit-for-bit.

## 7. Acceptance criteria

- Every epoch produces `epoch_XXXX.pth`, `last.pth`, and (on improvement)
  `best.pth`; `--resume auto` continues at the next epoch with optimizer, LR,
  sampler, best CER, and RNG restored.
- `events.jsonl` and `train.log` exist and contain the schema above.
- `deitnetra dashboard --run-dir ...` serves a live-updating page and attention
  artifacts.
- Training auto-starts the dashboard unless `--no-dashboard`, and logs the URL.
- Each epoch writes 3 attention heatmap/overlay pairs and encoder stats; a
  failure in diagnostics does not fail training.
- `pytest` is green; the real-checkpoint smoke still passes.
