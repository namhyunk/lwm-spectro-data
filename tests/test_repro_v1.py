"""Tests for the Dropbox v1 reproduction path (branch repro/dropbox-v1).

Fast unit tests run anywhere the generator env imports. Integration tests need the real DeepMIMO cache
(Dropbox LWM-Spectro-Data/deepmimo_cache) and are skipped when it is absent:
    LS_TEST_DEEPMIMO_CACHE   dir with <city>_3p5_samples.pkl  (default /scratch/$USER/lwm_spectro_dropbox/deepmimo_cache)
    LS_TEST_V1_CACHE_REF     reference pre-0919 coding cache built by b057a5a's own code (analyze/261204_coding_cache_h5.py)
    LS_TEST_DROPBOX_ROOT     Dropbox mirror root, for the configuration-dict check

Run:  /scratch/$USER/envs/lwm-spectro-gen/bin/python -m pytest -q tests/test_repro_v1.py
"""

from __future__ import annotations

import getpass
import glob
import os
import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ks_2samp  # noqa: F401  (load conda libstdc++ before TF)

from core.seeding import SeedPolicy, stable_u32
from core.receiver_pipeline import (
    ALL_CITIES, GenerationConfig, generate_unit, load_city_channel_samples, mcs_internal_name, plan_units,
    rate_folder, resolve_cities,
)

USER = getpass.getuser()
DEEPMIMO = Path(os.environ.get("LS_TEST_DEEPMIMO_CACHE", f"/scratch/{USER}/lwm_spectro_dropbox/deepmimo_cache"))
V1_REF = Path(os.environ.get("LS_TEST_V1_CACHE_REF",
                             f"/scratch/{USER}/lwm_spectro_repro/analyze/261204_h5/coding_cache_pre0919"))
DROPBOX = Path(os.environ.get("LS_TEST_DROPBOX_ROOT", f"/scratch/{USER}/lwm_spectro_dropbox"))
needs_deepmimo = pytest.mark.skipif(not (DEEPMIMO / "city_0_newyork_3p5_samples.pkl").exists(),
                                    reason="real DeepMIMO cache not available")


# ------------------------------------------------------------------------------------------- unit tests
@pytest.mark.parametrize("mcs,expected", [
    ("QPSK_1/2", "QPSK_500"), ("QPSK_1/3", "QPSK_333"), ("QAM64_2/3", "QAM64_667"),
    ("QAM64_5/6", "QAM64_833"), ("QAM256_3/4", "QAM256_750"), ("BPSK_500", "BPSK_500"),
])
def test_mcs_internal_name(mcs, expected):
    assert mcs_internal_name(mcs) == expected


def test_rate_folder_matches_release_layout():
    assert [rate_folder(r) for r in (1/3, 1/2, 2/3, 3/4, 5/6)] == ["rate1-3", "rate1-2", "rate2-3", "rate3-4", "rate5-6"]


def test_resolve_cities():
    assert len(resolve_cities(["all"])) == 20 == len(ALL_CITIES)
    assert resolve_cities(["city_1"]) == ["city_1_losangeles"]      # not city_10..19
    assert resolve_cities(["city_19_oklahoma"]) == ["city_19_oklahoma"]
    with pytest.raises(ValueError):
        resolve_cities(["city_99"])


def test_seed_policy_deterministic_is_stable_and_keyed():
    p = SeedPolicy()
    # pinned values: must never change, or regenerated datasets silently change
    assert p.channel_selection("city_0_newyork") == stable_u32(0, "channel_selection", "city_0_newyork") == 2150416633
    assert p.noise("city_0_newyork", "WiFi", "QPSK_500", 3) == 239121835
    assert p.tdl("city_0_newyork", "WiFi", "QPSK_500", 10, "static", 3) == 2122947521
    # noise seed is shared across SNR/mobility (as in the original run); TDL seed is not
    assert p.tdl("c", "WiFi", "QPSK_500", 10, "static", 0) != p.tdl("c", "WiFi", "QPSK_500", 15, "static", 0)
    assert SeedPolicy(base_seed=1).noise("c", "s", "m", 0) != p.noise("c", "s", "m", 0)


def test_seed_policy_legacy_matches_original_mechanism():
    p = SeedPolicy("legacy")
    assert p.tdl("c", "s", "m", 0, "static", 0) is None and p.neoradium_global() is None
    assert p.noise("c", "s", "m", 1) == hash(("c", "s", "m", 1)) % (2**32)
    with pytest.raises(ValueError):
        SeedPolicy("random")


def test_plan_units_default_is_full_release():
    units = plan_units(GenerationConfig())
    assert len(units) == 20 * 22                      # 20 cities x (8 WiFi + 7 LTE + 7 5G) MCS
    assert units[0] == ("city_0_newyork", "WiFi", "BPSK_500")
    sub = plan_units(GenerationConfig(scenarios=["city_0"], standards=["5G"], mcs=["QAM256_3/4"]))
    assert sub == [("city_0_newyork", "5G", "QAM256_750")]
    with pytest.raises(ValueError):
        plan_units(GenerationConfig(standards=["LTE"], mcs=["QAM256_3/4"]))


def test_lfs_pointer_is_rejected(tmp_path):
    (tmp_path / "city_0_newyork_3p5_samples.pkl").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:5c32\nsize 986443\n")
    with pytest.raises(FileNotFoundError, match="Git LFS pointer"):
        load_city_channel_samples(str(tmp_path), "city_0_newyork")


# ------------------------------------------------------------------------------------- integration tests
@pytest.mark.skipif(not V1_REF.exists(), reason="reference pre-0919 coding cache not available")
def test_v1_coding_cache_matches_b057a5a_build(tmp_path):
    from core.signal_generator import default_prbs_path
    from core.v1_coding_cache import ensure_v1_coding_cache, load_entry

    manifest = ensure_v1_coding_cache(tmp_path, Path(default_prbs_path()), SeedPolicy())
    assert len(manifest) == 22
    for name in manifest:
        a, ra = load_entry(tmp_path / name)
        b, rb = load_entry(V1_REF / name)
        assert ra == rb and np.array_equal(a.astype(np.float32), b.astype(np.float32)), name


def _unit_cfg(out: Path, coding: Path, **kw) -> GenerationConfig:
    return GenerationConfig(scenarios=["city_0"], standards=["WiFi"], mcs=["QPSK_1/2"], snr_levels=[10],
                            mobilities=["pedestrian"], num_samples=4, output_dir=str(out), deepmimo_cache_dir=str(DEEPMIMO),
                            coding_cache_dir=str(coding), timestamp="T0", **kw)


def _load_one(root: Path) -> dict:
    (p,) = glob.glob(str(root / "**" / "spectrogram_6160samples_512FFT.pkl"), recursive=True)
    with open(p, "rb") as f:
        return pickle.load(f)


@needs_deepmimo
def test_deterministic_mode_is_byte_identical_and_valid(tmp_path):
    from core.receiver_pipeline import create_multi_city_dataset

    for run in ("a", "b"):
        create_multi_city_dataset(_unit_cfg(tmp_path / run, tmp_path / "coding"))
    a, b = _load_one(tmp_path / "a"), _load_one(tmp_path / "b")
    assert a["spectrograms"].shape == (4, 128, 128) and a["spectrograms"].dtype == np.float32
    assert np.isfinite(a["spectrograms"]).all()
    assert a["spectrograms"].tobytes() == b["spectrograms"].tobytes()
    assert a["configuration"] == b["configuration"] and a["statistics"] == b["statistics"]
    # a different base seed gives a different realisation
    create_multi_city_dataset(_unit_cfg(tmp_path / "c", tmp_path / "coding", base_seed=1))
    assert _load_one(tmp_path / "c")["spectrograms"].tobytes() != a["spectrograms"].tobytes()


@needs_deepmimo
@pytest.mark.skipif(not (DROPBOX / "city_0_newyork").exists(), reason="Dropbox mirror not available")
def test_configuration_matches_dropbox_release(tmp_path):
    from core.receiver_pipeline import create_multi_city_dataset

    create_multi_city_dataset(_unit_cfg(tmp_path / "g", tmp_path / "coding"))
    gen = _load_one(tmp_path / "g")
    (ref_p,) = glob.glob(str(DROPBOX / "city_0_newyork/WiFi/QPSK/rate1-2/SNR10dB/pedestrian/**/*.pkl"), recursive=True)
    with open(ref_p, "rb") as f:
        ref = pickle.load(f)
    assert set(gen) == set(ref)
    assert gen["configuration"] == ref["configuration"]


def test_snr_log_concurrent_writers_single_header(tmp_path):
    """Several worker processes appending at once -> exactly one header, no lost rows."""
    import multiprocessing as mp
    from core.receiver_pipeline import SNR_LOG_HEADER
    log_path = str(tmp_path / "snr_statistics.csv")
    rows = [f"city_0,WiFi,QPSK_1/2,rate1-2,{i},static,1,0,0,0,0,30720000.00,384,288\n" for i in range(64)]
    with mp.get_context("spawn").Pool(8) as pool:
        pool.starmap(_append_one, [(log_path, r) for r in rows])
    lines = open(log_path).read().splitlines(keepends=True)
    assert lines.count(SNR_LOG_HEADER) == 1 and lines[0] == SNR_LOG_HEADER
    assert sorted(lines[1:]) == sorted(rows)


def _append_one(log_path: str, row: str) -> None:
    from core.receiver_pipeline import append_snr_log
    append_snr_log(log_path, row)


def test_parallel_failure_cancels_pending_units(tmp_path, caplog):
    """A failing unit stops the run: the error propagates and units not yet started are cancelled."""
    from core.receiver_pipeline import create_multi_city_dataset
    cfg = GenerationConfig(scenarios=["city_0"], standards=["WiFi"], snr_levels=[10], mobilities=["static"],
                           num_samples=2, output_dir=str(tmp_path / "out"),
                           deepmimo_cache_dir=str(tmp_path / "no_such_cache"), coding_mode="as-is",
                           write_manifest=False)
    assert len(plan_units(cfg)) == 8
    with caplog.at_level("ERROR"), pytest.raises(Exception):
        create_multi_city_dataset(cfg, workers=2)
    assert "cancelled" in caplog.text
