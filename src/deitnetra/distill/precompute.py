"""Teacher logits precomputation for knowledge distillation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..cli.tokenizer import SimpleTokenizer
from ..paths import resolve_path


def load_and_resize(path: str | Path, img_height: int = 48) -> torch.Tensor:
    """Grayscale + aspect-preserving resize to img_height, values in [0,1]."""
    with Image.open(path) as im:
        image = im.convert("L")
    
    aspect = image.width / image.height
    new_width = int(img_height * aspect)
    new_width = max(int(100 * 0.5), new_width, 1)
    
    image = image.resize((new_width, img_height), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)


def chunk_and_normalize(img: torch.Tensor) -> list[torch.Tensor]:
    """Overlapping 100-px windows, right-padded with white, normalised to [-1,1]."""
    _, _, width = img.shape
    stride = 100 - 16
    chunks: list[torch.Tensor] = []
    start = 0
    
    while start < width:
        end = min(start + 100, width)
        chunk = img[:, :, start:end]
        
        if chunk.shape[-1] < 100:
            pad = 100 - chunk.shape[-1]
            chunk = F.pad(chunk, (0, pad), value=1.0)  # White padding
        
        # Normalize to [-1, 1]
        chunk = chunk * 2.0 - 1.0
        chunks.append(chunk)
        
        if end == width:
            break
        start += stride
    
    return chunks


def build_teacher() -> torch.nn.Module:
    """Build a dummy teacher model for precomputation."""
    # This is a placeholder - in practice you'd load a real teacher model
    class DummyTeacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(100 * 48, 384)
            self.decoder = torch.nn.TransformerDecoder(
                torch.nn.TransformerDecoderLayer(384, 8, 1536, 0.1),
                num_layers=2,
            )
            self.out_proj = torch.nn.Linear(384, 2101)
        
        def forward(self, chunk_lists, labels):
            # Simplified forward pass
            B = len(chunk_lists)
            max_chunks = max(len(chunks) for chunks in chunk_lists)
            
            # Process chunks
            chunk_embs = []
            for chunks in chunk_lists:
                chunk_embs_batch = []
                for chunk in chunks:
                    flat = chunk.flatten()
                    emb = self.proj(flat).unsqueeze(0)  # (1, 384)
                    chunk_embs_batch.append(emb)
                
                # Pad to max_chunks
                while len(chunk_embs_batch) < max_chunks:
                    chunk_embs_batch.append(torch.zeros(1, 384))
                chunk_embs.append(torch.cat(chunk_embs_batch))  # (max_chunks, 384)
            
            # Stack and transpose for transformer
            memory = torch.stack(chunk_embs).transpose(0, 1)  # (max_chunks, B, 384)
            
            # Decode
            tgt = labels[:, :-1].transpose(0, 1)  # (T-1, B)
            out = self.decoder(tgt, memory)
            logits = self.out_proj(out.transpose(0, 1))  # (B, T-1, vocab)
            return logits
    
    return DummyTeacher()


def build_shard_metadata(
    positions: list[int],
    row_starts: list[int],
    row_ends: list[int],
    shard_size: int,
) -> list[dict]:
    """Build per-shard metadata entries with the real number of positions written.

    Args:
        positions: Number of token positions written per shard.
        row_starts: First manifest row (inclusive) covered by each shard.
        row_ends: One-past-last manifest row covered by each shard.
        shard_size: Maximum samples per shard (kept for reference/validation).

    Returns:
        One metadata dict per shard, in shard order.
    """
    return [
        {
            "prefix": f"shard{i:04d}",
            "row_start": int(row_starts[i]),
            "row_end": int(row_ends[i]),
            "positions": int(positions[i]),
        }
        for i in range(len(positions))
    ]


def precompute_teacher(
    manifest_path: str,
    out_dir: str,
    device: str = "cpu",
    topk: int = 32,
    batch_size: int = 32,
    shard_size: int = 20000,
    tokenizer: SimpleTokenizer | None = None,
) -> None:
    """Precompute teacher logits for knowledge distillation.
    
    Args:
        manifest_path: Path to the manifest file.
        out_dir: Output directory for the precomputed logits.
        device: Device to run on.
        topk: Number of top logits to keep.
        batch_size: Batch size for processing.
        shard_size: Number of samples per shard.
        tokenizer: Tokenizer used to encode sample text. Defaults to
            ``SimpleTokenizer()`` when not provided.
    """
    if tokenizer is None:
        tokenizer = SimpleTokenizer()
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load manifest
    samples = []
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            samples.append(row)
    
    print(f"Processing {len(samples)} samples...")
    
    # Build teacher
    teacher = build_teacher().to(device)
    teacher.eval()
    
    # Process in shards
    shard_idx = 0
    shard_positions: list[int] = []
    
    for i in range(0, len(samples), shard_size):
        shard_samples = samples[i:i + shard_size]
        print(f"Processing shard {shard_idx + 1} ({len(shard_samples)} samples)...")
        
        shard_idx_list = []
        shard_prob_list = []
        shard_offsets = [0]
        
        for j, sample in enumerate(shard_samples):
            try:
                # Load and process image
                img = load_and_resize(sample["image"])
                chunks = chunk_and_normalize(img)
                
                # Create chunk list (batch of 1)
                chunk_lists = [chunks]
                
                # Encode text
                text = sample["text"]
                tokens = tokenizer.encode(text)
                labels = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
                
                # Get teacher logits
                with torch.no_grad():
                    logits = teacher(chunk_lists, labels)  # (1, T-1, vocab)
                
                # Get top-k for each position
                probs = F.softmax(logits, dim=-1)
                topk_vals, topk_idxs = torch.topk(probs, topk, dim=-1)
                
                # Store
                shard_idx_list.append(topk_idxs.squeeze(0).cpu().numpy())
                shard_prob_list.append(topk_vals.squeeze(0).cpu().numpy())
                shard_offsets.append(shard_offsets[-1] + topk_idxs.shape[1])
                
            except Exception as e:
                print(f"Error processing sample {j}: {e}")
                # Add empty entry
                shard_idx_list.append(np.zeros((0, topk), dtype=np.int16))
                shard_prob_list.append(np.zeros((0, topk), dtype=np.float16))
                shard_offsets.append(shard_offsets[-1])
        
        # Save shard
        prefix = f"shard{shard_idx:04d}"
        
        # Concatenate all arrays
        idx_array = np.concatenate(shard_idx_list, axis=0)
        prob_array = np.concatenate(shard_prob_list, axis=0)
        offset_array = np.array(shard_offsets, dtype=np.int64)
        
        # Save to files
        idx_array.astype(np.int16).tofile(out_dir / f"{prefix}.idx.i16")
        prob_array.astype(np.float16).tofile(out_dir / f"{prefix}.prob.f16")
        offset_array.tofile(out_dir / f"{prefix}.offsets.i64")
        
        # Record the real number of positions written for this shard.
        shard_positions.append(int(offset_array[-1]))
        
        shard_idx += 1
    
    # Save metadata
    row_starts = [i * shard_size for i in range(shard_idx)]
    row_ends = [min((i + 1) * shard_size, len(samples)) for i in range(shard_idx)]
    
    metadata = {
        "topk": topk,
        "rows": len(samples),
        "shards": build_shard_metadata(
            shard_positions, row_starts, row_ends, shard_size
        ),
    }
    
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Precomputation complete. Output in {out_dir}")


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Precompute teacher logits for KD")
    parser.add_argument("--manifest", required=True, help="Manifest file")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--device", default="cpu", help="Device to use")
    parser.add_argument("--topk", type=int, default=32, help="Top-K to keep")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--shard-size", type=int, default=20000, help="Samples per shard")
    
    args = parser.parse_args()
    
    precompute_teacher(
        args.manifest,
        args.out_dir,
        args.device,
        args.topk,
        args.batch_size,
        args.shard_size,
    )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())