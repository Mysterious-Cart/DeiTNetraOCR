# Training Observability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Every-epoch checkpoints + resume, structured JSONL logs, a zero-dependency live dashboard, and attention/encoder diagnostics.

**Architecture:** `RunLogger` writes `events.jsonl`/`train.log`; checkpoints gain RNG/best/step; a stdlib SSE dashboard serves the run; diagnostics hook cross-attention and encoder layers into PNG/NPY artifacts.

**Tech Stack:** Python 3.8+, PyTorch, NumPy, Pillow, stdlib `http.server`/`json`/`threading`.

**Spec:** `docs/superpowers/specs/2026-12-02-training-observability-design.md`

## Global Constraints

- No model forward-contract changes; diagnostics are read-only and must never fail training.
- Checkpoints: `epoch_XXXX.pth` every epoch + `last.pth` + `best.pth`; keep all.
- `--resume auto|PATH`; restore model/optimizer/epoch/best/RNG/sampler.
- Dashboard: stdlib only, bind `127.0.0.1`, default on in `train`, `--no-dashboard` disables.
- `pytest` must stay green; run with the CrPuOCR venv.
- No git worktree; commits conditional.

## Review Focus

- Resume must not double-count epochs or reset best CER/LR.
- SSE tail must survive partial lines and client disconnects.
- Artifact serving must reject path traversal.
- Attention token→grid mapping must handle truncation.
- Diagnostics failure must be logged, not raised.
- Dashboard must not block interpreter exit.

---

### Task A: RunLogger

**Files:** create `src/deitnetra/train/runlog.py`; test `tests/test_runlog.py`.
**Produces:** `RunLogger(out_dir, run_id=None)` with `event(name, **data)`, `log(message)`, `close()`; files `logs/events.jsonl`, `logs/train.log`.

- [ ] Test-first: events are JSONL with `ts`/`run_id`/`event`, `train.log` gets messages, concurrent appends stay whole.
- [ ] Implement with a `threading.Lock`, append+flush.
- [ ] Run `pytest tests/test_runlog.py -q`.

### Task B: Checkpoint/resume

**Files:** modify `src/deitnetra/train/checkpoint.py`; test `tests/test_checkpoint_resume.py`.
**Produces:** `save_checkpoint(..., best_cer=None, global_step=0, rng_state=None)`; `load_checkpoint` returns `best_cer`/`global_step`; `capture_rng_state`, `restore_rng_state`, `resolve_resume_path`, `validate_resume_config`.

- [ ] Test-first: per-epoch/last/best files, RNG roundtrip, resume metadata, config mismatch raises, `auto` resolves `last.pth`.
- [ ] Implement.
- [ ] Run `pytest tests/test_checkpoint_resume.py -q`.

### Task C: Training integration

**Files:** modify `src/deitnetra/train/loop.py`, `src/deitnetra/cli/train.py`; test `tests/test_train_observability.py`.
**Produces:** per-step `RunLogger` events with loss/LR/grad norm; every-epoch checkpoint trio; `--resume`, `--no-dashboard`, `--dashboard-port`, `--no-open`, `--no-diagnostics`, `--diag-samples`; dashboard auto-start; diagnostics call.

- [ ] Test-first: a 2-step run writes `events.jsonl`, `epoch_0001.pth`/`last.pth`; resume starts at epoch 2; `--no-dashboard` keeps tests headless.
- [ ] Implement; keep `train_one_epoch` backward-compatible or update the existing test.
- [ ] Run the focused test and full suite.

### Task D: Dashboard (parallel lane)

**Files:** create `src/deitnetra/dashboard/{__init__,server}.py`, `static/{index.html,app.js,style.css}`, `src/deitnetra/cli/dashboard.py`; test `tests/test_dashboard.py`.
**Produces:** `DashboardServer(run_dir, host, port).start(background=True) -> url`, `.stop()`; routes `/`, `/api/state`, `/events` (SSE), `/artifacts/<path>`.

- [ ] Test-first: port-0 server, `/` 200, state parses, SSE yields an appended line, traversal 404.
- [ ] Implement server + self-contained UI.
- [ ] Run `pytest tests/test_dashboard.py -q`.

### Task E: Diagnostics (parallel lane)

**Files:** create `src/deitnetra/diagnostics/{__init__,attention,encoder}.py`; test `tests/test_diagnostics.py`.
**Produces:** `encoder_stats(model, image) -> dict`; `capture_attention(model, image, tokenizer, out_dir, epoch, sample_idx, max_steps=16) -> dict` writing `attention/epoch_XXXX/sample_i_{heatmap,overlay}.png` and `.npy`.

- [ ] Test-first: attention rows sum to 1, PNG sizes match, token→grid mapping, encoder keys, capture failure does not raise.
- [ ] Implement cross-attention hooks + grid mapping + colormap overlay.
- [ ] Run `pytest tests/test_diagnostics.py -q`.

### Task F: Reconcile + verify

- [ ] Wire the dashboard URL and diagnostics artifacts into `cli/train.py` (owned by the orchestrator).
- [ ] `pytest -q` all green.
- [ ] 1-epoch smoke with dashboard disabled; resume for epoch 2; dashboard standalone serves the run.
- [ ] Commit on `main`.

## Self-Review

- Coverage: runlog (A), checkpoint/resume (B), integration (C), dashboard (D), diagnostics (E), verification (F).
- Interfaces consistent: `RunLogger`, `DashboardServer`, `encoder_stats`, `capture_attention`.
- Review Focus items each have a task/test.
