"""Repository path helpers. Avoid machine-specific absolute paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, os.PathLike]


def repo_root() -> Path:
    """Return the repository root (parent of ``utils/``)."""
    return Path(__file__).resolve().parent.parent


def resolve_path(path: Optional[PathLike], base: Optional[PathLike] = None) -> Optional[Path]:
    """
    Resolve ``path`` against the repository root (or ``base``).

    Absolute paths and ``~`` expansion are preserved. ``None`` stays ``None``.
    """
    if path is None or str(path).strip() == "":
        return None

    candidate = Path(str(path)).expanduser()
    if candidate.is_absolute():
        return candidate

    root = Path(base).expanduser() if base is not None else repo_root()
    return (root / candidate).resolve()


def ensure_dir(path: PathLike) -> Path:
    """Create ``path`` (and parents) if needed and return it as a Path."""
    directory = Path(path).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return directory
