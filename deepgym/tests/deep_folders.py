"""Folders in one another, deeper than a path can be long."""

from __future__ import annotations

import os
from pathlib import Path


def deep_folder(folder: Path, levels: int, name: str = 'd') -> Path:
    """Make *folder* with so many levels in it, step by step, as no path may be that long."""
    folder.mkdir()
    at = os.open(folder, os.O_RDONLY)
    for _ in range(levels):
        os.mkdir(name, dir_fd=at)
        inner = os.open(name, os.O_RDONLY, dir_fd=at)
        os.close(at)
        at = inner
    os.close(at)
    return folder
