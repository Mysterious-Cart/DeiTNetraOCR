"""Manifest data structure for line OCR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LineSample:
    """A single line sample from a manifest."""
    image_path: Path
    text: str
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LineSample:
        """Create from a dictionary."""
        return cls(
            image_path=Path(data["image"]),
            text=data["text"]
        )


def read_manifest(path: str | Path) -> list[LineSample]:
    """Read a TSV manifest file.
    
    Args:
        path: Path to the manifest file.
        
    Returns:
        List of line samples.
    """
    import csv
    
    samples = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            samples.append(LineSample.from_dict(row))
    return samples