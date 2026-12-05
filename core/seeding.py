"""Seed policy for spectrogram generation.

Every random draw that reaches a released spectrogram goes through one of these keys:

=================  =====================================================  =========================
key                legacy (Dropbox v1 run, 2025-09)                       deterministic (default)
=================  =====================================================  =========================
channel selection  ``hash(scenario) % 2**32``                             md5(base, scenario)
AWGN noise         ``hash((scenario, std, mcs_name, idx)) % 2**32``       md5(base, same key)
TDL fading         NeoRadium global RNG, unseeded (OS entropy)            md5(base, std, mcs, snr, mob, idx)
channel coding     ``hash((std, modulation, str(rate))) % 2**32``         md5(base, same key)
=================  =====================================================  =========================

``legacy`` reproduces the *mechanism* of the original run: Python salts ``hash()`` per process
(PYTHONHASHSEED unset) and the TDL phases come from OS entropy, so two legacy runs never match bit for bit.
``deterministic`` keeps the same key structure (e.g. the AWGN seed is shared across SNR / mobility for a
given sample, channel selection depends on the scenario only), so the joint distribution is unchanged,
but the output is byte-identical for the same ``base_seed``.

See docs/progress/261204_dropbox_v1_repro.md (H2, Step 2).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Optional

MODES = ("deterministic", "legacy")


def stable_u32(*parts: Any) -> int:
    """32-bit seed from md5 of ``"|".join(parts)`` — identical across processes and machines."""
    key = "|".join(str(p) for p in parts)
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


@dataclass(frozen=True)
class SeedPolicy:
    """Seeds for one generation run.

    Args:
        mode: ``"deterministic"`` (default) or ``"legacy"``.
        base_seed: mixed into every deterministic seed; ignored in legacy mode.
    """

    mode: str = "deterministic"
    base_seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown seed mode {self.mode!r}; expected one of {MODES}")

    @property
    def legacy(self) -> bool:
        return self.mode == "legacy"

    def channel_selection(self, scenario: str) -> int:
        """Seed for ``random.sample`` over the scenario's cached channel samples."""
        if self.legacy:
            return hash(scenario) % (2**32)
        return stable_u32(self.base_seed, "channel_selection", scenario)

    def noise(self, scenario: str, standard: str, mcs_name: str, sample_idx: int) -> int:
        """AWGN seed (shared across SNR and mobility for the same sample, as in the original run)."""
        if self.legacy:
            return hash((scenario, standard, mcs_name, sample_idx)) % (2**32)
        return stable_u32(self.base_seed, "noise", scenario, standard, mcs_name, sample_idx)

    def tdl(self, scenario: str, standard: str, mcs_name: str, snr_db: float,
            mobility: str, sample_idx: int) -> Optional[int]:
        """NeoRadium TdlChannel seed; ``None`` (unseeded) in legacy mode."""
        if self.legacy:
            return None
        return stable_u32(self.base_seed, "tdl", scenario, standard, mcs_name, snr_db, mobility, sample_idx)

    def coding(self, standard: str, modulation: str, code_rate: float) -> int:
        """Seed handed to SionnaChannelCoding (only affects CommPy random-parity fallbacks)."""
        if self.legacy:
            return hash((standard, modulation, str(code_rate))) % (2**32)
        return stable_u32(self.base_seed, "coding", standard, modulation, str(code_rate))

    def neoradium_global(self) -> Optional[int]:
        """Seed for NeoRadium's global RNG (catches any unseeded use); ``None`` in legacy mode."""
        if self.legacy:
            return None
        return stable_u32(self.base_seed, "neoradium_global")

    def describe(self) -> Dict[str, Any]:
        """JSON-serialisable description for manifest.json."""
        return {
            "mode": self.mode,
            "base_seed": None if self.legacy else self.base_seed,
            "hash": "python hash() (salted per process)" if self.legacy else "md5(base_seed|tag|key...)[:8] -> uint32",
            "keys": {
                "channel_selection": "(scenario)",
                "noise": "(scenario, standard, mcs_name, sample_idx)",
                "tdl": "unseeded (NeoRadium global RNG)" if self.legacy else "(scenario, standard, mcs_name, snr_db, mobility, sample_idx)",
                "coding": "(standard, modulation, str(code_rate))",
            },
        }


def seed_neoradium_global(policy: SeedPolicy) -> None:
    """Seed NeoRadium's global ``random`` object in deterministic mode (no-op for legacy)."""
    seed = policy.neoradium_global()
    if seed is None:
        return
    # `neoradium/__init__.py` does `from .random import random`, so `neoradium.random` is the RanGen object
    # itself (it shadows the submodule); `import neoradium.random as m` would NOT give the module.
    from neoradium import random as nr_global

    nr_global.setSeed(seed)
