"""Training script for DeiTNetraOCR."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import yaml

from ..config import Config
from ..data.batching import build_dataloader, read_sizes_cached
from ..data.manifest import read_manifest
from ..distill.teacher import TeacherLogits
from ..model.model import DeiTNetraOCR
from ..model.collapse import collapse_report
from ..model.layerscale import gamma_summary
from ..train.checkpoint import (
    load_checkpoint,
    restore_optimizer_lrs,
    resolve_resume_path,
    restore_rng_state,
    save_checkpoint,
    validate_resume_config,
)
from ..train.control import (
    ControlState,
    TrainingStopped,
    apply_start_overrides,
    parameter_groups,
    wipe_run_dir,
)
from ..train.evaluate import evaluate_teacher_forced, evaluate_greedy
from ..train.loop import train_one_epoch
from ..train.replica import build_replicas, replica_drift, train_one_epoch_replicas
from ..train.runlog import RunLogger
from ..train.schedule import (
    get_lr_schedule,
    group_lrs,
    head_warmup_factor,
    normalize_stages,
    stage_for_epoch,
    staged_group_lrs,
)
from ..train.weights import (
    load_bilstm_weights,
    load_decoder_weights,
    load_encoder_weights,
)
from .tokenizer import SimpleTokenizer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train DeiTNetraOCR")
    parser.add_argument("--config", default="configs/base.yaml", help="Config file")
    parser.add_argument("--train-manifest", default=None,
                        help="Training manifest (default: config data.train_manifest)")
    parser.add_argument("--dev-manifest", default=None,
                        help="Development manifest (default: config data.dev_manifest)")
    parser.add_argument("--out-dir", default="artifacts", help="Output directory")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of epochs (default: config, or the resumed run's target)")
    parser.add_argument("--batch-tokens", type=int, default=None,
                        help="Batch token budget (default: config)")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Max images per batch (default: config)")
    parser.add_argument("--enc-d-model", type=int, default=None,
                        help="Encoder dimension (default: config; 0 = same as d_model)")
    parser.add_argument("--device", default="cpu", help="Device to use")
    parser.add_argument("--multi-gpu", type=int, default=0,
                        help="Number of GPUs to train on with replicated models "
                             "(0 = single device; 2 = one replica per GPU)")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="DataLoader worker processes (default: 0)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Base learning rate (default: config)")
    parser.add_argument("--max-steps", type=int, default=0, help="Max steps per epoch (0=all)")
    parser.add_argument("--max-tokens-per-line", type=int, default=None,
                        help="Max tokens per line (default: config)")
    parser.add_argument("--layer-scale-init", type=float, default=None,
                        help="LayerScale init value (default: config; 0.0 disables LayerScale)")
    parser.add_argument("--init-encoder", default=None,
                        help="Path to a DeiT checkpoint to seed the encoder from")
    parser.add_argument("--init-encoder-layer-scale", type=float, default=None,
                        help="After seeding the encoder, set its LayerScale gamma "
                             "(1.0 = pretrained blocks at full strength; default: keep "
                             "the configured layer_scale_init, which damps them to 1%%)")
    parser.add_argument("--init-decoder", default=None,
                        help="Path to a Netra checkpoint to seed the decoder from")
    parser.add_argument("--init-bilstm", default=None,
                        help="Path to a Netra checkpoint to seed the BiLSTM from")
    parser.add_argument("--init-netra", default=None,
                        help="Path to a Netra checkpoint; seeds both the decoder and BiLSTM")
    parser.add_argument("--bilstm", action="store_true",
                        help="Enable the one-layer bidirectional context smoother")
    parser.add_argument("--stem-layers", type=int, default=0,
                        help="0=keep config, 1=single strided patch conv, 3=3-layer conv stem "
                             "(CNN inductive bias: locality + weight sharing before attention)")
    parser.add_argument("--qk-norm", action="store_true", help="per-head q/k LayerNorm on decoder attention")
    parser.add_argument("--decoder-lr-scale", type=float, default=None,
                        help="decoder LR as a multiple of base_lr (default: config). Use >1 "
                             "(e.g. 8.0) for a freshly initialised decoder that must learn from scratch.")
    parser.add_argument("--xattn-lr-scale", type=float, default=None,
                        help="cross-attention LR as a further multiple of the decoder LR "
                             "(default: config)")
    parser.add_argument("--head-warmup-epochs", type=int, default=None,
                        help="Ramp the decoder and cross-attention groups linearly over this "
                             "many epochs while the rest of the model runs at full LR "
                             "(default: config, 0 = no extra ramp)")
    parser.add_argument("--kd-weight", type=float, default=None,
                        help="Knowledge-distillation loss weight (default: config, 0 = off)")
    parser.add_argument("--kd-temp", type=float, default=None,
                        help="KD softmax temperature (default: config, 2.0)")
    parser.add_argument("--teacher-dir", default=None,
                        help="Precomputed teacher-logit directory (see "
                             "python -m deitnetra.cli.precompute)")
    parser.add_argument("--eos-weight", type=float, default=None,
                        help="Loss weight for the EOS token (default: config, 1.0)")
    parser.add_argument("--log-every", type=int, default=None,
                        help="Log every N steps (default: config, 100)")
    parser.add_argument("--resume", default=None,
                        help="Resume from 'auto' (<out-dir>/last.pth) or a checkpoint path")
    parser.add_argument("--no-dashboard", action="store_true", default=None,
                        help="Do not start the live dashboard")
    parser.add_argument("--dashboard-port", type=int, default=None,
                        help="Dashboard port (default: config, 8765)")
    parser.add_argument("--no-open", action="store_true", default=None,
                        help="Do not open the dashboard in a browser")
    parser.add_argument("--no-diagnostics", action="store_true", default=None,
                        help="Skip attention/encoder diagnostics")
    parser.add_argument("--diag-samples", type=int, default=None,
                        help="Dev samples captured per epoch (default: config, 3)")
    
    return parser.parse_args()


def _apply_cli_overrides(config: Config, args: argparse.Namespace) -> Config:
    """Apply CLI arguments to a loaded config.

    A Netra seed implies the BiLSTM it contains, so requesting one enables
    ``use_bilstm`` even when the flag is omitted.
    """
    if args.epochs is not None:
        config.train.epochs = args.epochs
    if args.batch_tokens is not None:
        config.train.batch_tokens = args.batch_tokens
    if args.max_images is not None:
        config.train.max_batch_images = args.max_images
    if args.lr is not None:
        config.train.base_lr = args.lr
    if args.enc_d_model is not None:
        config.model.enc_d_model = args.enc_d_model

    if args.max_tokens_per_line is not None:
        config.model.max_tokens_per_line = args.max_tokens_per_line
    if args.layer_scale_init is not None:
        config.model.layer_scale_init = args.layer_scale_init
    if args.stem_layers > 0:
        config.model.stem_layers = args.stem_layers
    if args.qk_norm:
        config.model.qk_norm = True
    if args.bilstm or args.init_netra or args.init_bilstm:
        config.model.use_bilstm = True
    if args.decoder_lr_scale is not None:
        config.train.decoder_lr_scale = args.decoder_lr_scale
    if args.xattn_lr_scale is not None:
        config.train.xattn_lr_scale = args.xattn_lr_scale
    if args.head_warmup_epochs is not None:
        config.train.head_warmup_epochs = args.head_warmup_epochs
    if args.kd_weight is not None:
        config.train.kd_weight = args.kd_weight
    if args.kd_temp is not None:
        config.train.kd_temp = args.kd_temp
    if args.teacher_dir is not None:
        config.train.teacher_dir = args.teacher_dir
    if args.eos_weight is not None:
        config.train.eos_weight = args.eos_weight
    if args.log_every is not None:
        config.train.log_every = args.log_every
    if args.no_dashboard is not None:
        config.train.dashboard = not args.no_dashboard
    if args.dashboard_port is not None:
        config.train.dashboard_port = args.dashboard_port
    if args.no_open is not None:
        config.train.dashboard_open = not args.no_open
    if args.no_diagnostics is not None:
        config.train.diagnostics = not args.no_diagnostics
    if args.diag_samples is not None:
        config.train.diag_samples = args.diag_samples
    return config


def _seed_everything(seed: int) -> None:
    """Seed python, numpy and torch so init and shuffling are reproducible."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _group_label(group_id: str) -> str:
    """Human-friendly label for a control freeze group id."""
    parts = group_id.split(".")
    if len(parts) == 3 and parts[1] == "layers" and parts[2].isdigit():
        return f"{parts[0]} L{int(parts[2]) + 1}"
    if len(parts) == 4 and parts[1] == "layers" and parts[2].isdigit():
        suffix = "cross-attn" if parts[3] == "cross_attn" else parts[3]
        return f"{parts[0]} L{int(parts[2]) + 1} {suffix}"
    return group_id.replace(".", " ")


def _format_peak(value: float | None) -> str:
    return "frozen" if value is None else f"{value:.1e}"


_STAGE_GROUP_KEY = {"pixel": "encoder", "decoder": "decoder", "cross-attn": "cross_attn"}


def _apply_stage_trainability(model, optimizer, stage: dict) -> list[str]:
    """Set ``requires_grad`` for every optimizer group to match ``stage``.

    Returns the group names that are frozen in this stage, for logging.
    """
    frozen: list[str] = []
    for group in optimizer.param_groups:
        name = group.get("name")
        key = _STAGE_GROUP_KEY.get(name)
        trainable = True if key is None else not stage["frozen"][key]
        if not trainable:
            frozen.append(str(name))
        for param in group["params"]:
            param.requires_grad_(trainable)
    return frozen


def _restart_argv() -> list[str]:
    """Arguments that re-execute this trainer in a detached process.

    ``python -m deitnetra.cli.train`` leaves ``sys.argv[0]`` pointing at
    ``train.py``, which cannot be run as a script (it uses package-relative
    imports), and the ``deitnetra-train`` console script is a native launcher.
    Running the module through ``-c`` works for both while keeping the
    interpreter and inherited environment.

    ``--resume`` is stripped: a dashboard Restart is a fresh run, not a resume.
    """
    rest: list[str] = []
    skip_next = False
    for arg in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg == "--resume":
            skip_next = True
            continue
        if str(arg).startswith("--resume="):
            continue
        rest.append(arg)
    return [
        "-c",
        "from deitnetra.cli.train import main; raise SystemExit(main())",
        *rest,
    ]


def _relaunch(argv: list[str]) -> bool:
    """Spawn a fresh trainer process with the same arguments.

    Returns ``True`` when the child was created.  A failed relaunch must not
    take the current process down - the caller keeps running instead.
    """
    cmd = [sys.executable, *argv]
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    try:
        subprocess.Popen(
            cmd,
            cwd=os.getcwd(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )
        return True
    except Exception as exc:  # pragma: no cover - depends on the host process table
        print(f"relaunch failed, staying alive: {exc}", flush=True)
        return False


def _spawn_standalone_dashboard(run_dir: Path, port: int) -> bool:
    """Start a detached dashboard that outlives this trainer process.

    The embedded dashboard runs inside the trainer, so it dies with it. Serving
    a stopped or finished run from its own process keeps the page usable.
    """
    cmd = [
        sys.executable,
        "-c",
        "from deitnetra.cli.dashboard import main; raise SystemExit(main())",
        "--run-dir", str(run_dir),
        "--port", str(int(port)),
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    try:
        subprocess.Popen(
            cmd,
            cwd=os.getcwd(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )
        return True
    except Exception as exc:  # pragma: no cover - host process table dependent
        print(f"could not keep the dashboard running: {exc}", flush=True)
        return False


def _keep_dashboard_alive(dashboard, out_dir: Path, port: int, log) -> bool:
    """Replace the in-process dashboard with a detached one.

    Stops the embedded server first so the child can bind the same port, then
    spawns the standalone launcher. Returns ``True`` when the child started.
    """
    if dashboard is None:
        return False
    try:
        dashboard.stop()
    except Exception:
        pass
    time.sleep(0.6)
    if _spawn_standalone_dashboard(out_dir, port):
        log(f"Dashboard kept alive at http://127.0.0.1:{port}/")
        return True
    return False


def main() -> int:
    """Main training function."""
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A dashboard Restart is destructive: wipe before the logger opens so the
    # new run starts with a clean logs/events.jsonl and no checkpoints.
    if ControlState(out_dir).consume_fresh_start():
        wiped = wipe_run_dir(out_dir)
        print(f"Fresh start: wiped {len(wiped)} entries from {out_dir}", flush=True)
    run_log = RunLogger(out_dir)
    dashboard = None

    try:
        with open(args.config, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        config = _apply_cli_overrides(Config.from_dict(config_dict), args)
        _seed_everything(config.train.seed)

        if args.multi_gpu > 0:
            if not torch.cuda.is_available():
                raise RuntimeError("--multi-gpu needs CUDA")
            if args.multi_gpu > torch.cuda.device_count():
                raise RuntimeError(
                    f"--multi-gpu {args.multi_gpu} but only "
                    f"{torch.cuda.device_count()} CUDA device(s) visible"
                )
            device = torch.device("cuda:0")
        else:
            device = torch.device(args.device)
        use_bf16 = device.type == "cuda"
        run_log.event(
            "run_start",
            config={
                "model": config.model.__dict__,
                "train": config.train.__dict__,
                "data": config.data.__dict__,
                "tokenizer": config.tokenizer.__dict__,
            },
            argv=sys.argv,
            device=str(device),
            resume=args.resume,
        )
        run_log.event("status", state="running")
        run_log.log(f"Training on {device}, bf16={use_bf16}")

        if config.train.dashboard:
            try:
                from ..dashboard.server import DashboardServer
                dashboard = DashboardServer(out_dir, port=config.train.dashboard_port)
                url = dashboard.start(background=True)
                run_log.log(f"Dashboard: {url}")
                run_log.event("dashboard", url=url)
                if dashboard.note:
                    run_log.log(f"Dashboard: {dashboard.note}")
                if config.train.dashboard_open:
                    import webbrowser
                    webbrowser.open(url)
            except Exception as exc:
                run_log.log(f"Dashboard unavailable: {exc}")

        run_log.log("Loading data...")
        train_manifest = args.train_manifest or config.data.train_manifest
        dev_manifest = args.dev_manifest or config.data.dev_manifest
        train_samples = read_manifest(train_manifest)
        dev_samples = read_manifest(dev_manifest)

        teacher = None
        if config.train.kd_weight > 0.0:
            if not config.train.teacher_dir:
                raise ValueError(
                    "--kd-weight > 0 requires --teacher-dir "
                    "(run python -m deitnetra.cli.precompute first)"
                )
            teacher = TeacherLogits(config.train.teacher_dir, train_manifest)
            run_log.log(
                f"KD teacher: {len(teacher.shards)} shard(s), top-{teacher.k}, "
                f"weight={config.train.kd_weight}, temp={config.train.kd_temp}"
            )

        tokenizer = SimpleTokenizer(config.tokenizer.char2idx_json)

        run_log.log("Creating model...")
        model = DeiTNetraOCR(config.model).to(device)

        if args.init_encoder:
            load_encoder_weights(
                model, args.init_encoder, run_log.log,
                layer_scale=args.init_encoder_layer_scale,
            )
        if args.init_netra:
            load_decoder_weights(model, args.init_netra, run_log.log)
            load_bilstm_weights(model, args.init_netra, run_log.log)
        else:
            if args.init_decoder:
                load_decoder_weights(model, args.init_decoder, run_log.log)
            if args.init_bilstm:
                load_bilstm_weights(model, args.init_bilstm, run_log.log)

        total_params = sum(p.numel() for p in model.parameters())
        run_log.log(f"Model has {total_params:,} parameters")

        default_lr = {
            "pixel": config.train.base_lr,
            "decoder": config.train.base_lr * config.train.decoder_lr_scale,
            "xattn": (
                config.train.base_lr
                * config.train.decoder_lr_scale
                * config.train.xattn_lr_scale
            ),
        }
        control = ControlState(out_dir, lr=default_lr)
        # Seed the file with this run's defaults (so the dashboard shows the
        # real LRs) and clear live flags left over from a previous run; a
        # stale ``stop`` would otherwise abort the restarted run immediately.
        startup_state = control.read()
        if (
            not control.path.exists()
            or startup_state.get("stop")
            or startup_state.get("paused")
        ):
            startup_state["stop"] = None
            startup_state["paused"] = False
            control.write(startup_state)

        groups = parameter_groups(model)
        run_log.event(
            "control_schema",
            groups=[
                {"id": group_id, "label": _group_label(group_id), "params": count}
                for group_id, count in groups.items()
            ],
            lr=default_lr,
        )

        overrides = control.consume_pending_restart()
        if overrides:
            applied = apply_start_overrides(model, overrides, config)
            overrides_lr = applied
            frozen = list(overrides.get("freeze") or [])
            run_log.log(
                "Control overrides on startup: lr pixel=%.3e, decoder=%.3e, "
                "cross-attn=%.3e; frozen groups=%s"
                % (
                    overrides_lr["pixel"],
                    overrides_lr["decoder"],
                    overrides_lr["xattn"],
                    ", ".join(frozen) if frozen else "(none)",
                )
            )
            run_log.event(
                "control", action="applied", lr=overrides_lr, freeze=frozen
            )
        else:
            overrides_lr = default_lr

        run_log.log("Creating data loaders...")
        workers = args.num_workers if args.num_workers is not None else 0
        sizes = read_sizes_cached(
            train_samples, Path(str(train_manifest) + ".sizes.tsv")
        )
        if args.multi_gpu > 1:
            shards = [train_samples[i :: args.multi_gpu] for i in range(args.multi_gpu)]
            size_shards = [sizes[i :: args.multi_gpu] for i in range(args.multi_gpu)]
        else:
            shards = [train_samples]
            size_shards = [sizes]
        train_loaders = [
            build_dataloader(
                shard,
                config.train.batch_tokens,
                config.train.max_batch_images,
                config.model.patch_size,
                config.model.max_tokens_per_line,
                tokenizer,
                config.model.max_decode_len,
                num_workers=workers,
                shuffle=True,
                seed=config.train.seed + index,
                max_factor=config.model.max_factor,
                nhead=config.model.nhead,
                sizes=size_shards[index],
            )
            for index, shard in enumerate(shards)
        ]
        train_loader = train_loaders[0]
        dev_loader = build_dataloader(
            dev_samples,
            config.train.batch_tokens,
            config.train.max_batch_images,
            config.model.patch_size,
            config.model.max_tokens_per_line,
            tokenizer,
            config.model.max_decode_len,
            num_workers=0,
            shuffle=False,
            seed=config.train.seed,
            max_factor=config.model.max_factor,
            nhead=config.model.nhead,
        )

        run_log.log("Creating optimizer...")
        base_lr = overrides_lr["pixel"]
        pixel_lr = overrides_lr["pixel"]
        decoder_lr = overrides_lr["decoder"]
        xattn_lr = overrides_lr["xattn"]
        # lr_scale keeps each group's ratio to the pixel LR so the epoch
        # schedule (which multiplies lr * lr_scale) preserves the intent.
        decoder_scale = decoder_lr / pixel_lr if pixel_lr else 1.0
        xattn_scale = xattn_lr / pixel_lr if pixel_lr else 1.0

        optimizer_cls = (
            torch.optim.AdamW
            if str(getattr(config.train, "optimizer", "adam")).lower() == "adamw"
            else torch.optim.Adam
        )

        def make_optimizer(target_model):
            """Build the three-group optimizer for ``target_model``."""
            pixel_params = []
            decoder_params = []
            cross_attn_params = []
            for name, param in target_model.named_parameters():
                # Freezing is decided per stage, so every tensor stays in an
                # optimizer group even when it is frozen right now; a frozen
                # tensor simply has no gradient and Adam leaves it alone until a
                # later stage unfreezes it.
                if "decoder" in name:
                    if "multihead_attn" in name:
                        cross_attn_params.append(param)
                    else:
                        decoder_params.append(param)
                else:
                    pixel_params.append(param)
            groups = [
                {"params": pixel_params, "lr": pixel_lr, "lr_scale": 1.0, "name": "pixel"},
                {"params": decoder_params, "lr": decoder_lr, "lr_scale": decoder_scale,
                 "name": "decoder"},
                {"params": cross_attn_params, "lr": xattn_lr, "lr_scale": xattn_scale,
                 "name": "cross-attn"},
            ]
            return optimizer_cls(groups, weight_decay=config.train.weight_decay)

        optimizer = make_optimizer(model)
        run_log.log("  lr groups: pixel %.1e (%d tensors) | decoder %.1e (%d) | cross-attn %.1e (%d)"
                    % (pixel_lr, len(optimizer.param_groups[0]["params"]),
                       decoder_lr, len(optimizer.param_groups[1]["params"]),
                       xattn_lr, len(optimizer.param_groups[2]["params"])))
        if optimizer_cls is torch.optim.AdamW and config.train.weight_decay > 0.0:
            run_log.log(f"  optimizer: AdamW, weight_decay={config.train.weight_decay:g}")
        # load_state_dict replaces param groups with the checkpoint's, including
        # their old lr/lr_scale; keep the values we just computed.
        intended_lrs = [
            (float(group["lr"]), float(group.get("lr_scale", 1.0)))
            for group in optimizer.param_groups
        ]
        lr_fn = get_lr_schedule(config.train.scheduler)

        start_epoch = 0
        best_cer = float("inf")
        global_step = 0
        resume_path = resolve_resume_path(out_dir, args.resume)
        if resume_path is not None:
            meta = load_checkpoint(
                resume_path, model, optimizer, device=device,
                strict=True, log=run_log.log,
            )
            validate_resume_config(model, meta["config"])
            restore_optimizer_lrs(optimizer, intended_lrs)
            # load_state_dict rebuilt the groups from the checkpoint, which drops
            # the "name" labels used to target the head warmup ramp.
            for name, group in zip(("pixel", "decoder", "cross-attn"),
                                   optimizer.param_groups):
                group.setdefault("name", name)
            start_epoch = int(meta["epoch"]) + 1
            best_cer = float(meta["best_cer"])
            global_step = int(meta["global_step"])
            restore_rng_state(meta.get("rng_state"))
            if args.epochs is None:
                saved_train = (meta.get("config") or {}).get("train", {})
                if "epochs" in saved_train:
                    config.train.epochs = int(saved_train["epochs"])
            run_log.event("resume", path=str(resume_path), start_epoch=start_epoch,
                          best_cer=best_cer, global_step=global_step)
            run_log.event("status", state="running")
            run_log.log(f"Resumed from {resume_path} at epoch {start_epoch + 1}")

        if start_epoch >= config.train.epochs:
            run_log.log(f"Nothing to do: checkpoint epoch {start_epoch}, target {config.train.epochs}")
            run_log.event("status", state="completed", message="already complete")
            return 0

        replica_models = [model]
        replica_optimizers = [optimizer]
        replica_devices = [device]
        if args.multi_gpu > 1:
            if config.train.kd_weight > 0.0:
                raise ValueError("--multi-gpu does not support knowledge distillation yet")
            replica_devices = [
                torch.device(f"cuda:{index}") for index in range(args.multi_gpu)
            ]
            replica_models, replica_optimizers = build_replicas(
                model, optimizer, replica_devices, make_optimizer
            )
            run_log.log(
                "Multi-GPU: %d replicas on %s"
                % (len(replica_devices), ", ".join(str(d) for d in replica_devices))
            )
            run_log.event(
                "multi_gpu", replicas=len(replica_devices),
                devices=[str(d) for d in replica_devices],
            )

        stages = normalize_stages(config.train.stages, config.train.epochs)
        if stages:
            run_log.log("  stage curriculum:")
            for stage in stages:
                run_log.log(
                    "    %-8s epochs %d-%d | encoder %s | decoder %s | cross-attn %s"
                    % (
                        stage["name"],
                        stage["start"] + 1,
                        stage["end"],
                        _format_peak(stage["peak"]["encoder"]),
                        _format_peak(stage["peak"]["decoder"]),
                        _format_peak(stage["peak"]["cross_attn"]),
                    )
                )

        run_log.log("Starting training...")
        relaunch_argv = _restart_argv()
        stop_request: TrainingStopped | None = None
        current_epoch = start_epoch
        for epoch in range(start_epoch, config.train.epochs):
            state = control.poll()
            if state.get("stop"):
                stop_request = TrainingStopped(restart=state["stop"] == "restart")
                break
            if state.get("paused"):
                control.wait_if_paused(run_log.log)
                state = control.poll()
                if state.get("stop"):
                    stop_request = TrainingStopped(restart=state["stop"] == "restart")
                    break
            current_epoch = epoch

            for loader in train_loaders:
                if hasattr(loader.batch_sampler, "set_epoch"):
                    loader.batch_sampler.set_epoch(epoch)

            if stages:
                stage = stage_for_epoch(stages, epoch) or stages[-1]
                frozen = _apply_stage_trainability(
                    replica_models[0], replica_optimizers[0], stage
                )
                for replica_model, replica_optimizer in zip(
                    replica_models[1:], replica_optimizers[1:]
                ):
                    _apply_stage_trainability(replica_model, replica_optimizer, stage)
                lrs = staged_group_lrs(stage, epoch, optimizer.param_groups)
                for replica_optimizer in replica_optimizers:
                    for group, group_lr in zip(replica_optimizer.param_groups, lrs):
                        group["lr"] = group_lr
                run_log.event("epoch_start", epoch=epoch, lr=lrs, stage=stage["name"])
                frozen_note = f", frozen={','.join(frozen)}" if frozen else ""
                run_log.log(
                    f"Epoch {epoch + 1}/{config.train.epochs}, stage={stage['name']} "
                    f"lr=[{', '.join(f'{v:.1e}' for v in lrs)}]{frozen_note}"
                )
            else:
                lr = lr_fn(epoch, config.train.epochs, base_lr,
                           config.train.min_lr, config.train.warmup_epochs)
                lrs = group_lrs(
                    lr, optimizer.param_groups, epoch,
                    head_warmup_epochs=config.train.head_warmup_epochs,
                )
                for replica_optimizer in replica_optimizers:
                    for group, group_lr in zip(replica_optimizer.param_groups, lrs):
                        group["lr"] = group_lr
                run_log.event("epoch_start", epoch=epoch, lr=lrs)
                warm = head_warmup_factor(epoch, config.train.head_warmup_epochs)
                warm_note = (f" (head warmup {warm:.0%})" if warm < 1.0 else "")
                run_log.log(f"Epoch {epoch + 1}/{config.train.epochs}, lr={lr:.2e}{warm_note}")

            epoch_started = time.time()
            start_time = time.time()
            try:
                if len(replica_models) > 1:
                    train_loss, train_targets, grad_norm, steps = train_one_epoch_replicas(
                        replica_models,
                        replica_optimizers,
                        train_loaders,
                        replica_devices,
                        grad_clip_norm=config.train.grad_clip_norm,
                        log_every=config.train.log_every,
                        max_steps=args.max_steps,
                        logger=run_log,
                        epoch=epoch,
                        control=control,
                    )
                else:
                    train_loss, train_targets, grad_norm, steps = train_one_epoch(
                        model,
                        train_loader,
                        optimizer,
                        device,
                        use_bf16,
                        max_steps=args.max_steps,
                        grad_clip_norm=config.train.grad_clip_norm,
                        kd_weight=config.train.kd_weight,
                        kd_temp=config.train.kd_temp,
                        eos_weight=config.train.eos_weight,
                        teacher=teacher,
                        log_every=config.train.log_every,
                        logger=run_log,
                        epoch=epoch,
                        control=control,
                    )
            except TrainingStopped as stop:
                stop_request = stop
                break
            global_step += steps
            train_time = time.time() - start_time

            if len(replica_models) > 1:
                drift = replica_drift(replica_models)
                run_log.event("replica_drift", epoch=epoch, max_abs=drift,
                              replicas=len(replica_models))
                if drift > 1e-6:
                    run_log.log(f"  WARNING: replica weight drift {drift:.3e} exceeds 1e-6")
                    # Re-sync so evaluation and every later epoch start from the
                    # master's exact weights rather than a diverged replica.
                    for replica_model in replica_models[1:]:
                        replica_model.load_state_dict(model.state_dict())

            dev_cer = evaluate_teacher_forced(model, dev_loader, tokenizer, device, use_bf16)
            greedy_cer = evaluate_greedy(model, dev_loader, tokenizer, device, use_bf16)

            gate_stats = {}
            first_batch = None
            try:
                first_batch = next(iter(dev_loader))
                if first_batch is not None and first_batch["images"]:
                    sample_image = first_batch["images"][0].to(device)
                    gate_stats.update(collapse_report(model, sample_image, config.model.sos_id))
                    gate_stats.update(gamma_summary(model))
                    parts = []
                    for key in ("memory_cos", "xattn_entropy", "xattn_step_cos"):
                        if key in gate_stats:
                            parts.append(f"{key}={gate_stats[key]:.4f}")
                    if "memory_tokens" in gate_stats:
                        parts.append(f"tokens={int(gate_stats['memory_tokens'])}")
                    if "gamma_encoder_mean" in gate_stats:
                        parts.append(
                            f"gamma_enc={gate_stats['gamma_encoder_mean']:.4f}"
                        )
                    if "gamma_decoder_mean" in gate_stats:
                        parts.append(
                            f"gamma_dec={gate_stats['gamma_decoder_mean']:.4f}"
                        )
                    run_log.log(f"  gate: {', '.join(parts)}")
            except Exception as exc:
                run_log.event("error", message=str(exc), where="gate")

            diag_stats = {}
            artifacts = []
            if config.train.diagnostics:
                try:
                    from ..diagnostics.attention import capture_attention
                    from ..diagnostics.encoder import encoder_stats
                    diag_images = []
                    for diag_batch in dev_loader:
                        if diag_batch is not None:
                            diag_images.extend(diag_batch["images"])
                        if len(diag_images) >= config.train.diag_samples:
                            break
                    if diag_images:
                        diag_stats = encoder_stats(model, diag_images[0].to(device))
                        for i in range(min(config.train.diag_samples, len(diag_images))):
                            result = capture_attention(
                                model, diag_images[i].to(device), tokenizer,
                                out_dir, epoch + 1, i,
                            )
                            if "error" in result:
                                run_log.event("error", message=result["error"], where="attention")
                            else:
                                artifacts.append(result)
                except Exception as exc:
                    run_log.event("error", message=str(exc), where="diagnostics")
                run_log.event(
                    "diagnostics",
                    epoch=epoch,
                    encoder=diag_stats,
                    artifacts=artifacts,
                )

            run_log.log(f"  Train loss: {train_loss:.4f} ({train_targets} targets)")
            run_log.log(f"  Dev CER (teacher-forced): {dev_cer:.4f}")
            run_log.log(f"  Dev CER (greedy): {greedy_cer:.4f}")
            run_log.log(f"  Time: {train_time:.1f}s")

            is_best = dev_cer < best_cer
            if is_best:
                best_cer = dev_cer

            # Write best before last: a crash between writes must not leave
            # last.pth ahead of a missing best.pth.
            for name, best_flag in (
                (f"epoch_{epoch + 1:04d}.pth", is_best),
                ("best.pth", True),
                ("last.pth", is_best),
            ):
                if name == "best.pth" and not is_best:
                    continue
                target = out_dir / name
                save_checkpoint(
                    target, model, config, epoch, dev_cer, optimizer,
                    is_best=best_flag, best_cer=best_cer, global_step=global_step,
                )
                run_log.event("checkpoint", epoch=epoch, path=str(target),
                              is_best=best_flag, best_cer=best_cer)

            run_log.event(
                "epoch_end",
                epoch=epoch,
                train_loss=train_loss,
                targets=train_targets,
                cer_teacher=dev_cer,
                cer_greedy=greedy_cer,
                grad_norm=grad_norm,
                gate=gate_stats,
                encoder=diag_stats,
                artifacts=artifacts,
                train_seconds=train_time,
                seconds=time.time() - epoch_started,
                global_step=global_step,
                best_cer=best_cer,
            )

            state = control.poll()
            if state.get("stop"):
                stop_request = TrainingStopped(restart=state["stop"] == "restart")
                break
            if state.get("paused"):
                control.wait_if_paused(run_log.log)
                state = control.poll()
                if state.get("stop"):
                    stop_request = TrainingStopped(restart=state["stop"] == "restart")
                    break

        if stop_request is not None:
            run_log.log("Stopping on dashboard request")
            if not stop_request.restart:
                stop_target = out_dir / "last.pth"
                try:
                    save_checkpoint(
                        stop_target, model, config, current_epoch, best_cer, optimizer,
                        is_best=False, best_cer=best_cer, global_step=global_step,
                    )
                    run_log.event(
                        "checkpoint", epoch=current_epoch, path=str(stop_target),
                        is_best=False, best_cer=best_cer, reason="stop",
                    )
                except Exception as exc:  # a failed stop-save must not block shutdown
                    run_log.event("error", message=str(exc), where="stop-checkpoint")
            run_log.event("status", state="stopped", restart=bool(stop_request.restart))
            if stop_request.restart:
                # Restart is destructive: the child wipes the run dir (see
                # fresh_start) and starts at epoch 0, so don't bother saving.
                run_log.log("Restart: wiping this run and starting from epoch 0")
                # Stop the dashboard before spawning: on Windows a second
                # listener on the same port shadows the first and the child
                # would serve a dead UI.
                if dashboard is not None:
                    try:
                        dashboard.stop()
                    except Exception:
                        pass
                    dashboard = None
                time.sleep(0.5)
                if _relaunch(relaunch_argv):
                    return 0
                run_log.log("relaunch failed, staying alive")
                return 1
            # A plain Stop should not take the dashboard down with it: hand the
            # finished run to a standalone server before this process exits.
            control.clear_stop()
            if dashboard is not None:
                port = int(dashboard.port)
                _keep_dashboard_alive(dashboard, out_dir, port, run_log.log)
                dashboard = None
            return 0

        run_log.log(f"Training complete. Best CER: {best_cer:.4f}")
        run_log.event("status", state="completed", best_cer=best_cer)
        if dashboard is not None:
            port = int(dashboard.port)
            _keep_dashboard_alive(dashboard, out_dir, port, run_log.log)
            dashboard = None
        return 0
    except Exception as exc:
        run_log.event("error", message=str(exc), traceback=traceback.format_exc())
        run_log.event("status", state="failed", message=str(exc))
        run_log.log(f"Training failed: {exc}")
        return 1
    finally:
        if dashboard is not None:
            try:
                dashboard.stop()
            except Exception:
                pass
        run_log.close()


if __name__ == "__main__":
    sys.exit(main())