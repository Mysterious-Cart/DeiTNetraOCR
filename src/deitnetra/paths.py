"""Root-relative path resolution for the DeiTNetraOCR package.

This module provides utilities for resolving paths relative to the project root,
making the entire codebase movable without breaking absolute path references.
"""

from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    """Get the project root directory.
    
    Returns:
        Path to the project root directory.
    """
    return Path(__file__).resolve().parent.parent.parent.parent


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root.
    
    Args:
        path: Path to resolve, either absolute or relative to project root.
        
    Returns:
        Resolved absolute path.
    """
    path = Path(path)
    if path.is_absolute():
        return path
    return get_project_root() / path