"""Utility helpers for locating shared output directories."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def get_repo_root() -> Path:
    """Return the repository root based on this module location."""

    return Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def get_spectrogram_base_dir() -> Path:
    """Return the base directory where spectrogram artifacts should be stored."""

    env_path = os.environ.get("LS_SPECTROGRAM_DIR")
    if env_path:
        return Path(env_path).expanduser()

    d_drive_candidate = Path("/mnt/d/Namhyun/lwm_data")
    if d_drive_candidate.parent.exists():
        return d_drive_candidate

    return get_repo_root() / "spectrograms"

