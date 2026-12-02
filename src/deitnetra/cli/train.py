"""Training script for DeiTNetraOCR."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

from ..config import Config
from ..data.batching import build_dataloader
from ..data.manifest import read_manifest
from ..model.model import DeiTNetraOCR
from ..model.collapse import collapse_report
from ..model.layerscale import gamma_summary
from ..train.checkpoint import save_checkpoint
from ..train.evaluate import evaluate_teacher_forced, evaluate_greedy
from ..train.loop import train_one_epoch
from ..train.schedule import get_lr_schedule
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
    parser.add_argument("--train-manifest", required=True, help="Training manifest")
    parser.add_argument("--dev-manifest", required=True, help="Development manifest")
    parser.add_argument("--out-dir", default="artifacts", help="Output directory")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-tokens", type=int, default=8192, help="Batch token budget")
    parser.add_argument("--max-images", type=int, default=4, help="Max images per batch")
    parser.add_argument("--enc-d-model", type=int, default=384, help="Encoder dimension")
    parser.add_argument("--device", default="cpu", help="Device to use")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--max-steps", type=int, default=0, help="Max steps per epoch (0=all)")
    parser.add_argument("--max-tokens-per-line", type=int, default=0, help="Max tokens per line (0=keep config)")
    parser.add_argument("--layer-scale-init", type=float, default=0.01,
                        help="LayerScale init value (default 0.01; 0.0 disables LayerScale)")
    parser.add_argument("--init-encoder", default=None,
                        help="Path to a DeiT checkpoint to seed the encoder from")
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
    parser.add_argument("--decoder-lr-scale", type=float, default=0.1,
                        help="decoder LR as a multiple of base_lr. Use >1 (e.g. 8.0) for a "
                             "freshly initialised decoder that must learn from scratch.")
    parser.add_argument("--xattn-lr-scale", type=float, default=0.1,
                        help="cross-attention LR as a further multiple of the decoder LR")
    
    return parser.parse_args()


def _apply_cli_overrides(config: Config, args: argparse.Namespace) -> Config:
    """Apply CLI arguments to a loaded config.

    A Netra seed implies the BiLSTM it contains, so requesting one enables
    ``use_bilstm`` even when the flag is omitted.
    """
    config.train.epochs = args.epochs
    config.train.batch_tokens = args.batch_tokens
    config.train.max_batch_images = args.max_images
    config.train.base_lr = args.lr
    config.model.enc_d_model = args.enc_d_model

    if args.max_tokens_per_line > 0:
        config.model.max_tokens_per_line = args.max_tokens_per_line
    if args.layer_scale_init > 0.0:
        config.model.layer_scale_init = args.layer_scale_init
    if args.stem_layers > 0:
        config.model.stem_layers = args.stem_layers
    if args.qk_norm:
        config.model.qk_norm = True
    if args.bilstm or args.init_netra or args.init_bilstm:
        config.model.use_bilstm = True
    return config


def main() -> int:
    """Main training function."""
    args = parse_args()
    
    # Create output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load config
    with open(args.config, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    config = Config.from_dict(config_dict)
    
    config = _apply_cli_overrides(config, args)
    
    # Set device
    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"
    
    print(f"Training on {device}, bf16={use_bf16}")
    
    # Load data
    print("Loading data...")
    train_samples = read_manifest(args.train_manifest)
    dev_samples = read_manifest(args.dev_manifest)
    
    # Create tokenizer
    tokenizer = SimpleTokenizer(config.tokenizer.char2idx_json)
    
    # Create model
    print("Creating model...")
    model = DeiTNetraOCR(config.model).to(device)
    
    # Seed weights from checkpoints if provided
    if args.init_encoder:
        load_encoder_weights(model, args.init_encoder, print)
    if args.init_netra:
        load_decoder_weights(model, args.init_netra, print)
        load_bilstm_weights(model, args.init_netra, print)
    else:
        if args.init_decoder:
            load_decoder_weights(model, args.init_decoder, print)
        if args.init_bilstm:
            load_bilstm_weights(model, args.init_bilstm, print)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {total_params:,} parameters")
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader = build_dataloader(
        train_samples,
        config.train.batch_tokens,
        config.train.max_batch_images,
        config.model.patch_size,
        config.model.max_tokens_per_line,
        tokenizer,
        config.model.max_decode_len,
        num_workers=0,  # For CPU compatibility
        shuffle=True,
        seed=config.train.seed,
        max_factor=config.model.max_factor,
    )
    
    dev_loader = build_dataloader(
        dev_samples,
        config.train.batch_tokens,
        config.train.max_batch_images,
        config.model.patch_size,
        config.model.max_tokens_per_line,
        tokenizer,
        config.model.max_decode_len,
        num_workers=0,  # For CPU compatibility
        shuffle=False,
        seed=config.train.seed,
        max_factor=config.model.max_factor,
    )
    
    # Create optimizer with differential LR groups
    print("Creating optimizer...")
    base_lr = config.train.base_lr
    
    # Parameter groups
    pixel_params = []
    decoder_params = []
    cross_attn_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        if "decoder" in name:
            if "multihead_attn" in name:
                cross_attn_params.append(param)
            else:
                decoder_params.append(param)
        else:
            pixel_params.append(param)
    
    param_groups = [
        # lr_scale MUST be stored: the per-epoch update below reads it. Without the key
        # it defaults to 1.0 and silently flattens every group back to base_lr on the
        # first epoch, which makes differential LR exist only on paper.
        {"params": pixel_params, "lr": base_lr, "lr_scale": 1.0},
        {"params": decoder_params, "lr": base_lr * args.decoder_lr_scale,
         "lr_scale": args.decoder_lr_scale},
        {"params": cross_attn_params,
         "lr": base_lr * args.decoder_lr_scale * args.xattn_lr_scale,
         "lr_scale": args.decoder_lr_scale * args.xattn_lr_scale},
    ]
    print("  lr groups: pixel %.1e (%d tensors) | decoder %.1e (%d) | cross-attn %.1e (%d)"
          % (base_lr, len(pixel_params),
             base_lr * args.decoder_lr_scale, len(decoder_params),
             base_lr * args.decoder_lr_scale * args.xattn_lr_scale, len(cross_attn_params)))
    
    optimizer = torch.optim.Adam(param_groups, weight_decay=0.0)
    
    # Learning rate schedule
    lr_fn = get_lr_schedule(config.train.scheduler)
    
    # Training loop
    print("Starting training...")
    best_cer = float("inf")
    
    for epoch in range(config.train.epochs):
        # Refresh the batch sampler so shuffling differs per epoch
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        
        # Update learning rate
        lr = lr_fn(epoch, config.train.epochs, base_lr, config.train.min_lr, config.train.warmup_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        
        print(f"Epoch {epoch + 1}/{config.train.epochs}, lr={lr:.2e}")
        
        # Train
        start_time = time.time()
        train_loss, train_targets = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            use_bf16,
            max_steps=args.max_steps,
            grad_clip_norm=config.train.grad_clip_norm,
        )
        train_time = time.time() - start_time
        
        # Evaluate
        dev_cer = evaluate_teacher_forced(model, dev_loader, tokenizer, device, use_bf16)
        greedy_cer = evaluate_greedy(model, dev_loader, tokenizer, device, use_bf16)
        
        # Collapse gate check
        try:
            # Get first image from dev set
            first_batch = next(iter(dev_loader))
            if first_batch is not None and first_batch["images"]:
                sample_image = first_batch["images"][0].to(device)
                gate_stats = collapse_report(model, sample_image, config.model.sos_id)
                gamma_stats = gamma_summary(model)
                
                # Build gate line
                gate_parts = []
                if "memory_cos" in gate_stats:
                    gate_parts.append(f"memory_cos={gate_stats['memory_cos']:.4f}")
                if "xattn_entropy" in gate_stats:
                    gate_parts.append(f"xattn_entropy={gate_stats['xattn_entropy']:.4f}")
                if "xattn_step_cos" in gate_stats:
                    gate_parts.append(f"xattn_step_cos={gate_stats['xattn_step_cos']:.4f}")
                if "memory_tokens" in gate_stats:
                    gate_parts.append(f"tokens={int(gate_stats['memory_tokens'])}")
                if "gamma_mean" in gamma_stats:
                    gate_parts.append(f"gamma_mean={gamma_stats['gamma_mean']:.4f}")
                
                gate_line = f"gate: {', '.join(gate_parts)}"
                print(f"  {gate_line}")
        except Exception:
            # Never let the gate kill training
            pass
        
        # Print metrics
        print(f"  Train loss: {train_loss:.4f} ({train_targets} targets)")
        print(f"  Dev CER (teacher-forced): {dev_cer:.4f}")
        print(f"  Dev CER (greedy): {greedy_cer:.4f}")
        print(f"  Time: {train_time:.1f}s")
        
        # Save checkpoint
        is_best = dev_cer < best_cer
        if is_best:
            best_cer = dev_cer
        
        save_checkpoint(
            out_dir / "last.pth",
            model,
            config,
            epoch,
            dev_cer,
            optimizer,
            is_best=False,
        )
        
        if is_best:
            save_checkpoint(
                out_dir / "best.pth",
                model,
                config,
                epoch,
                dev_cer,
                optimizer,
                is_best=True,
            )
    
    print(f"Training complete. Best CER: {best_cer:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())