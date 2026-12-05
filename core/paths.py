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


def get_deepmimo_cache_dir() -> Path:
    """Directory holding ``<city>_3p5_samples.pkl`` (env ``LS_DEEPMIMO_CACHE_DIR``; default ``./deepmimo_cache``).

    The repo copy of ``deepmimo_cache/`` holds Git LFS pointers; the real files are on Dropbox
    (``LWM-Spectro-Data/deepmimo_cache``, sha256 == LFS oids of commit bee8f4a).
    """
    return Path(os.environ.get("LS_DEEPMIMO_CACHE_DIR", "./deepmimo_cache")).expanduser()


def get_coding_cache_dir() -> Path:
    """Directory of channel-coding caches (env ``LS_CODING_CACHE_DIR``; default ``./channel_coding_cache``)."""
    return Path(os.environ.get("LS_CODING_CACHE_DIR", "./channel_coding_cache")).expanduser()

