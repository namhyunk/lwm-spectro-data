"""Channel-coding cache of the Dropbox v1 release ("pre-09-19" coding).

Why this exists (docs/progress/261204_dropbox_v1_repro.md, H5):
    The cache key used by ``SignalGenerator._generate_iq_sequence`` is only ``(standard, modulation, rate)``.
    The 2025-09-23 run that produced the Dropbox data hit caches written by code before commit 27336e6
    (2025-09-19, e.g. b057a5a), which coded only the first ``2048 * bits_per_symbol`` PRBS bits.
    With that short coded sequence the GNU Radio output is tiled to ~12M samples (periodic TX).
    Without the cache the 67243db code codes ~3M bits instead (different TX) and crashes for 5G rate < 0.75
    (``apply_5g_coding`` negative filler). This module rebuilds those cache entries explicitly so the
    generator no longer depends on hidden local state.

Verified (analyze/261204_coding_cache_h5.py, A3): data regenerated with this cache is statistically
indistinguishable from Dropbox for all 462 city_0 conditions.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .mcs_configs import MCSManager
from .seeding import SeedPolicy

logger = logging.getLogger(__name__)

V1_SOURCE_SYMBOLS = 2048  # `test_vec_length` in b057a5a: source bits = 2048 * bits_per_symbol
STANDARDS = ("WiFi", "LTE", "5G")


def v1_cache_filename(standard: str, modulation: str, code_rate: float) -> str:
    """Same naming as SignalGenerator (e.g. ``WiFi_QPSK_rate0.500.pkl``)."""
    return f"{standard}_{modulation}_rate{float(code_rate):.3f}.pkl".replace("/", "_")


def v1_source_bits(prbs_data: bytes, bits_per_symbol: int) -> np.ndarray:
    """First ``2048 * bits_per_symbol`` bits of the PRBS file (b057a5a ``_generate_iq_sequence``)."""
    source_bits_needed = V1_SOURCE_SYMBOLS * bits_per_symbol
    bytes_needed = min((source_bits_needed + 7) // 8, len(prbs_data))
    return np.unpackbits(np.frombuffer(prbs_data[:bytes_needed], dtype=np.uint8))


def build_v1_entry(prbs_data: bytes, standard: str, modulation: str, code_rate: float,
                   bits_per_symbol: int, seed: int) -> Tuple[np.ndarray, float]:
    """Code the v1 source bits exactly as b057a5a did. Returns (coded_bits [n] float32, actual_rate)."""
    from .sionna_channel_coding import SionnaChannelCoding

    bits = v1_source_bits(prbs_data, bits_per_symbol)
    coded, actual_rate = SionnaChannelCoding().apply_channel_coding(bits, standard, modulation, code_rate, seed)
    coded = np.asarray(coded)  # b057a5a pickled a tf EagerTensor; store plain numpy (same values)
    assert coded.ndim == 1 and coded.size > 0, f"unexpected coded shape {coded.shape} for {standard} {modulation}"
    assert np.isfinite(coded).all(), "non-finite coded bits"
    return coded, float(actual_rate)


def entry_digest(coded: np.ndarray, actual_rate: float) -> str:
    """Type-independent digest of a cache entry (values as float32 + rate)."""
    h = hashlib.sha256(np.ascontiguousarray(np.asarray(coded, dtype=np.float32)).tobytes())
    h.update(repr(float(actual_rate)).encode())
    return h.hexdigest()


def load_entry(path: Path) -> Tuple[np.ndarray, float]:
    """Load a cache pickle written by any version (tf EagerTensor or numpy)."""
    with open(path, "rb") as f:
        coded, rate = pickle.load(f)
    if hasattr(coded, "numpy"):
        coded = coded.numpy()
    return np.asarray(coded), float(rate)


def ensure_v1_coding_cache(cache_dir: Path, prbs_path: Path, policy: SeedPolicy,
                           standards: Iterable[str] = STANDARDS, overwrite: bool = False) -> Dict[str, dict]:
    """Create (or verify) the v1 cache entries for ``standards`` in ``cache_dir``.

    An existing file whose content differs from the v1 entry raises ``ValueError`` (unless ``overwrite``):
    a stale cache from another coding mode would silently change the TX signal.

    Returns:
        {filename: {"sha256": entry_digest, "n_coded_bits": int, "actual_rate": float}}
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    prbs_data = Path(prbs_path).read_bytes()
    manifest: Dict[str, dict] = {}
    manager = MCSManager()
    for standard in standards:
        for cfg in manager.get_mcs_configs(standard):
            name = v1_cache_filename(standard, cfg.modulation, cfg.code_rate)
            path = cache_dir / name
            coded, rate = build_v1_entry(prbs_data, standard, cfg.modulation, cfg.code_rate, cfg.bits_per_symbol,
                                         policy.coding(standard, cfg.modulation, cfg.code_rate))
            digest = entry_digest(coded, rate)
            if path.exists() and not overwrite:
                old_coded, old_rate = load_entry(path)
                if entry_digest(old_coded, old_rate) != digest:
                    raise ValueError(f"{path} exists but is not the v1 coding entry "
                                     f"({old_coded.size} vs {coded.size} bits) — remove it or pass overwrite=True")
            else:
                with open(path, "wb") as f:
                    pickle.dump((coded, rate), f)
            manifest[name] = {"sha256": digest, "n_coded_bits": int(coded.size), "actual_rate": rate}
            logger.info("v1 coding cache %s: %d coded bits, rate %.3f", name, coded.size, rate)
    return manifest
