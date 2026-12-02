"""Precompute teacher logits for knowledge distillation."""

from __future__ import annotations

import argparse
import sys

from ..distill.precompute import precompute_teacher
from .tokenizer import SimpleTokenizer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Precompute teacher logits")
    parser.add_argument("--manifest", required=True, help="Manifest file")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--device", default="cpu", help="Device to use")
    parser.add_argument("--topk", type=int, default=32, help="Top-K to keep")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--shard-size", type=int, default=20000, help="Samples per shard")
    parser.add_argument("--vocab", default="data/netra/char2idx_cluster.json",
                        help="Cluster vocabulary JSON")
    
    return parser.parse_args()


def main() -> int:
    """Main precompute function."""
    args = parse_args()
    
    print(f"Precomputing teacher logits...")
    print(f"Manifest: {args.manifest}")
    print(f"Output: {args.out_dir}")
    print(f"Device: {args.device}")
    
    precompute_teacher(
        args.manifest,
        args.out_dir,
        args.device,
        args.topk,
        args.batch_size,
        args.shard_size,
        tokenizer=SimpleTokenizer(args.vocab),
    )
    
    print("Precomputation complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())