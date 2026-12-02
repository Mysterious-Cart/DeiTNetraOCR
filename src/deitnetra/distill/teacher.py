"""Teacher logits reader for knowledge distillation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TeacherLogits:
    """Random-access reader over the precomputed teacher top-K shards.
    
    Args:
        kd_dir: Directory produced by precompute_teacher.py.
        manifest_path: The manifest the teacher was computed over.
    """
    
    def __init__(self, kd_dir: str | Path, manifest_path: str | Path) -> None:
        self.dir = Path(kd_dir)
        meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.k = int(meta["topk"])
        self.rows = int(meta["rows"])
        self.shards = meta["shards"]
        
        # Open each shard's flat arrays as memory maps
        self._idx: list[np.memmap] = []
        self._prob: list[np.memmap] = []
        self._off: list[np.ndarray] = []
        for sh in self.shards:
            prefix = sh["prefix"]
            n_pos = int(sh["positions"])
            self._idx.append(np.memmap(
                self.dir / f"{prefix}.idx.i16", dtype=np.int16, mode="r",
                shape=(n_pos, self.k),
            ))
            self._prob.append(np.memmap(
                self.dir / f"{prefix}.prob.f16", dtype=np.float16, mode="r",
                shape=(n_pos, self.k),
            ))
            self._off.append(np.fromfile(
                self.dir / f"{prefix}.offsets.i64", dtype=np.int64,
            ))
        
        # row -> shard lookup
        self._row_start = np.array([s["row_start"] for s in self.shards], dtype=np.int64)
        self._row_end = np.array([s["row_end"] for s in self.shards], dtype=np.int64)
        
        # path -> manifest row
        self._path_to_row: dict[str, int] = {}
        with open(manifest_path, encoding="utf-8", newline="") as fh:
            import csv
            reader = csv.DictReader(fh, delimiter="\t")
            for i, rec in enumerate(reader):
                p = rec.get("image", "")
                if p and p not in self._path_to_row:
                    self._path_to_row[p] = i
    
    def _shard_for_row(self, row: int) -> int | None:
        """Find the shard containing a given row."""
        hits = np.where((self._row_start <= row) & (row < self._row_end))[0]
        if len(hits) == 0:
            return None
        return int(hits[0])
    
    def lookup(
        self,
        paths: list[str],
        max_len: int,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return (idx, prob, valid) for a batch, padded to ``max_len``.
        
        Args:
            paths: List of image paths.
            max_len: Maximum sequence length.
            device: Device to place tensors on.
            
        Returns:
            (idx, prob, valid) tuple or None if any path is missing.
        """
        B = len(paths)
        K = self.k
        idx_out = np.zeros((B, max_len, K), dtype=np.int64)
        prob_out = np.zeros((B, max_len, K), dtype=np.float32)
        valid_out = np.zeros((B, max_len), dtype=bool)
        
        for b, p in enumerate(paths):
            row = self._path_to_row.get(p)
            if row is None:
                return None
            s = self._shard_for_row(row)
            if s is None:
                return None
            local = row - int(self._row_start[s])
            off = self._off[s]
            a, z = int(off[local]), int(off[local + 1])
            length = z - a
            if length <= 0:
                continue
            n = min(length, max_len)
            idx_out[b, :n] = self._idx[s][a:a + n].astype(np.int64)
            prob_out[b, :n] = self._prob[s][a:a + n].astype(np.float32)
            valid_out[b, :n] = True
        
        return (
            torch.from_numpy(idx_out).to(device),
            torch.from_numpy(prob_out).to(device),
            torch.from_numpy(valid_out).to(device),
        )