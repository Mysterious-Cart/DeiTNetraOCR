"""Evaluation script for DeiTNetraOCR."""

from __future__ import annotations

import argparse
import sys

import torch
import yaml

from ..config import Config
from ..data.batching import build_dataloader
from ..data.manifest import read_manifest
from ..model.model import DeiTNetraOCR
from ..train.checkpoint import load_checkpoint
from ..train.evaluate import evaluate_teacher_forced, evaluate_greedy
from .tokenizer import SimpleTokenizer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate DeiTNetraOCR")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path")
    parser.add_argument("--config", default="configs/base.yaml", help="Config file")
    parser.add_argument("--manifest", required=True, help="Evaluation manifest")
    parser.add_argument("--device", default="cpu", help="Device to use")
    parser.add_argument("--max-samples", type=int, default=100, help="Max samples to evaluate")
    
    return parser.parse_args()


def main() -> int:
    """Main evaluation function."""
    args = parse_args()
    
    # Load config
    with open(args.config, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    config = Config.from_dict(config_dict)
    
    # Set device
    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"
    
    print(f"Evaluating on {device}, bf16={use_bf16}")
    
    # Load data
    print("Loading data...")
    samples = read_manifest(args.manifest)
    
    # Create tokenizer
    tokenizer = SimpleTokenizer(config.tokenizer.char2idx_json)
    
    # Create model
    print("Creating model...")
    model = DeiTNetraOCR(config.model).to(device)
    
    # Load checkpoint
    print("Loading checkpoint...")
    load_checkpoint(args.checkpoint, model, device=device)
    
    # Create data loader
    print("Creating data loader...")
    loader = build_dataloader(
        samples,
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
        nhead=config.model.nhead,
    )
    
    # Evaluate
    print("Evaluating...")
    teacher_forced_cer = evaluate_teacher_forced(model, loader, tokenizer, device, use_bf16)
    greedy_cer = evaluate_greedy(model, loader, tokenizer, device, use_bf16, args.max_samples)
    
    # Print results
    print(f"Teacher-forced CER: {teacher_forced_cer:.4f}")
    print(f"Greedy CER ({args.max_samples} samples): {greedy_cer:.4f}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())