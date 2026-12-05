"""
Analysis: Smoke regeneration of Dropbox LWM-Spectro-Data conditions with the original (67243db) pipeline
Date: 2026-12-04
Related progress log: docs/progress/261204_dropbox_v1_repro.md  (Step 1, A1 + mini A2)

Problem:
    Does the unmodified generator at commit 67243db, run in the pinned env (env/repro_dropbox_v1.yml)
    with the Dropbox deepmimo_cache, produce spectrogram files that match the released Dropbox files
    for the same condition (L1 format + L2 statistics)?  Each regeneration is run as a fresh process
    with its own PYTHONHASHSEED (recorded) — i.e. an independent re-draw of the original random process
    (salted hash() seeds + unseeded NeoRadium TDL), which is exactly how the Dropbox file was made.

    Method: the original create_multi_city_dataset() source is executed with only its config lines
    patched (scenarios / standards / snr_levels / speed_scenarios / MCS filter). The per-sample loop body
    is NOT re-implemented, so the regeneration path is byte-for-byte the original code.

Judgment Criteria (fixed before running):
    L1: 'configuration' dict identical, keys identical, array shape (1000,128,128) float32.
    L2 (smoke): for each condition, |Δ global mean| <= 0.5 dB, |Δ global std| <= 0.5 dB,
                Pearson corr of frequency profile (mean over samples & time) >= 0.99,
                and the Dropbox value lies within the replicate range ± 0.5 dB.
    Inconclusive if replicates themselves disagree by > 0.5 dB (band too wide to judge).

Conclusion (run 2026-12-04, K=3, no ./channel_coding_cache):
    UNEXPECTED: 5G QPSK 1/2 crashed in 3/3 replicates — apply_5g_coding(): ~3M bits split into
    8176/8184-bit blocks, _find_valid_ldpc_k(seg_k+24 > 8192) returns 8192, filler < 0 -> ValueError.
    Deterministic pure-Python bug for this input size, yet Dropbox has the 5G files -> the original run
    cannot have executed this path -> H5 (pre-0919 coding cache reuse), see analyze/261204_coding_cache_h5.py.
    WiFi/LTE: still in ~3M-bit channel coding after >30 min -> aborted (kill) to free CPU for A3; the
    "no cache" sensitivity arm was dropped (H5 already decided by crash logic + save-gap timing).
    Decision: REJECT "unmodified 67243db + empty cache" as the generating configuration; INVESTIGATE H5.

Usage:
    /scratch/$USER/envs/lwm-spectro-gen/bin/python -s -P analyze/261204_smoke_regen_vs_dropbox.py \
        --dropbox-root /scratch/$USER/lwm_spectro_dropbox \
        --work-root /scratch/$USER/lwm_spectro_repro/analyze/261204_a1 --replicates 3
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import pickle
import secrets
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("a1")

REPO = Path(__file__).resolve().parents[1]
RATE_DIR = {"1/3": "rate1-3", "1/2": "rate1-2", "2/3": "rate2-3", "3/4": "rate3-4", "5/6": "rate5-6"}

# Conditions with a Dropbox reference file already mirrored (city_0, QPSK 1/2, SNR10, static).
DEFAULT_CONDITIONS = [
    ("city_0_newyork", "WiFi", "QPSK_1/2", 10, "static"),
    ("city_0_newyork", "LTE", "QPSK_1/2", 10, "static"),
    ("city_0_newyork", "5G", "QPSK_1/2", 10, "static"),
]

# Exact config lines of core/receiver_pipeline.py @ 67243db -> replacement (must match exactly once).
PATCH_TARGETS = {
    'scenarios = ["city_0_newyork", "city_1_losangeles", "city_2_chicago", "city_3_houston", "city_4_phoenix"]': "scenarios = {scenarios!r}",
    'standards = ["WiFi", "LTE", "5G"]': "standards = {standards!r}",
    "snr_levels = [-5, 0, 5, 10, 15, 20, 25]  # Full range for production": "snr_levels = {snr_levels!r}",
    "speed_scenarios = {'static': 0, 'pedestrian': 1.5, 'vehicular': 30}": "speed_scenarios = {speed_scenarios!r}",
    "for config in mcs_configs:": "for config in [c for c in mcs_configs if c.mcs_name == {mcs!r}]:",
}
SPEEDS = {"static": 0, "pedestrian": 1.5, "vehicular": 30}


def mcs_internal_name(mcs: str) -> str:
    """'QPSK_1/2' -> 'QPSK_500' (mirrors MCSConfig.mcs_name in core/mcs_configs.py @ 67243db)."""
    mod, rate = mcs.split("_")
    num, den = rate.split("/")
    rate_str = f"{int(num) / int(den):.3f}".replace("0.", "").replace(".", "_")
    if rate_str.endswith("_"):
        rate_str = rate_str[:-1]
    return f"{mod}_{rate_str}"


# ----------------------------------------------------------------------------------------------
# Worker: run the original pipeline for exactly one condition (executed in a fresh subprocess)
# ----------------------------------------------------------------------------------------------
def run_worker(spec: dict[str, Any]) -> None:
    """Execute patched original create_multi_city_dataset() for one condition inside spec['workdir']."""
    workdir = Path(spec["workdir"])
    os.chdir(workdir)
    sys.path.insert(0, str(REPO))  # import `core` from the repo (67243db checkout)

    src_path = REPO / "core" / "receiver_pipeline.py"
    # The branch refactored receiver_pipeline.py after this analysis; patch the ORIGINAL source (67243db).
    import subprocess
    src = subprocess.check_output(["git", "-C", str(REPO), "show", "67243db:core/receiver_pipeline.py"], text=True)
    values = {
        "scenarios": [spec["scenario"]],
        "standards": [spec["standard"]],
        "snr_levels": [spec["snr"]],
        "speed_scenarios": {spec["mobility"]: SPEEDS[spec["mobility"]]},
        "mcs": mcs_internal_name(spec["mcs"]),
    }
    for target, repl in PATCH_TARGETS.items():
        n = src.count(target)
        assert n == 1, f"patch target found {n}x (expected 1): {target!r}"
        src = src.replace(target, repl.format(**values))

    import core  # noqa: F401  (package init imports gnuradio / sionna / neoradium like the original run)

    mod = types.ModuleType("core.receiver_pipeline")
    mod.__file__ = str(src_path)
    mod.__package__ = "core"
    sys.modules["core.receiver_pipeline"] = mod
    exec(compile(src, str(src_path), "exec"), mod.__dict__)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    t0 = time.time()
    mod.create_multi_city_dataset()
    print(json.dumps({"worker_done_sec": time.time() - t0}))


# ----------------------------------------------------------------------------------------------
# Driver helpers
# ----------------------------------------------------------------------------------------------
def prepare_workdir(workdir: Path, dropbox_root: Path) -> None:
    """Create workdir mirroring the original cwd layout (./core, ./source_material, ./deepmimo_cache)."""
    workdir.mkdir(parents=True, exist_ok=True)
    links = {
        "core": REPO / "core",
        "source_material": REPO / "source_material",
        "deepmimo_cache": dropbox_root / "deepmimo_cache",
    }
    for name, target in links.items():
        p = workdir / name
        if not p.exists():
            p.symlink_to(target)


def launch(spec: dict[str, Any], python: str) -> dict[str, Any]:
    """Run one worker subprocess with a recorded PYTHONHASHSEED; return spec + timing + exit code."""
    env = dict(os.environ)
    env.update({
        "PYTHONHASHSEED": str(spec["hashseed"]),
        "LS_SPECTROGRAM_DIR": str(Path(spec["workdir"]) / "out"),
        "OMP_NUM_THREADS": "2", "TF_NUM_INTRAOP_THREADS": "2", "TF_NUM_INTEROP_THREADS": "1",
        "TF_CPP_MIN_LOG_LEVEL": "2", "CUDA_VISIBLE_DEVICES": "",
    })
    log = Path(spec["workdir"]) / "worker.log"
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.call([python, "-s", "-P", __file__, "--worker", json.dumps(spec)],
                             stdout=fh, stderr=subprocess.STDOUT, env=env)
    return {**spec, "rc": rc, "sec": round(time.time() - t0, 1), "log": str(log)}


def find_output(workdir: Path) -> Path:
    hits = sorted(glob.glob(str(workdir / "out" / "**" / "spectrogram_6160samples_512FFT.pkl"), recursive=True))
    assert len(hits) == 1, f"expected 1 output pkl under {workdir}/out, found {len(hits)}"
    return Path(hits[0])


def dropbox_file(dropbox_root: Path, scenario: str, standard: str, mcs: str, snr: int, mob: str) -> Path:
    mod, rate = mcs.split("_")
    pat = (dropbox_root / scenario / standard / mod / RATE_DIR[rate] / f"SNR{snr}dB" / mob /
           "win384_ovlp288" / "6160samples" / "512FFT" / "*" / "spectrograms" / "spectrogram_6160samples_512FFT.pkl")
    hits = sorted(glob.glob(str(pat)))
    assert len(hits) == 1, f"expected 1 Dropbox file for {pat}, found {len(hits)}"
    return Path(hits[0])


def load(p: Path) -> dict[str, Any]:
    with open(p, "rb") as f:
        return pickle.load(f)


def summarize(d: dict[str, Any]) -> dict[str, Any]:
    s = d["spectrograms"]  # [1000, 128(freq), 128(time)] dB
    assert s.shape == (1000, 128, 128) and s.dtype == np.float32, (s.shape, s.dtype)
    assert np.isfinite(s).all(), "non-finite values in spectrogram"
    per_sample_mean = s.mean(axis=(1, 2))  # [1000]
    return {
        "mean": float(s.mean()), "std": float(s.std()), "min": float(s.min()), "max": float(s.max()),
        "floor_frac": float((s <= -119.99).mean()),
        "ps_mean_mu": float(per_sample_mean.mean()), "ps_mean_sd": float(per_sample_mean.std()),
        "freq_profile": s.mean(axis=(0, 2)).astype(np.float64),  # [128]
        "time_profile": s.mean(axis=(0, 1)).astype(np.float64),  # [128]
        "per_sample_mean": per_sample_mean.astype(np.float64),
    }


def compare(ref: dict[str, Any], regen: list[dict[str, Any]], ref_cfg: dict, regen_cfgs: list[dict]) -> dict[str, Any]:
    from scipy.stats import ks_2samp

    out: dict[str, Any] = {"cfg_equal": all(c == ref_cfg for c in regen_cfgs)}
    for k in ("mean", "std", "max", "floor_frac", "ps_mean_sd"):
        vals = [r[k] for r in regen]
        out[k] = {"dropbox": ref[k], "regen": vals, "delta_vs_regen_mean": ref[k] - float(np.mean(vals)),
                  "regen_range": float(np.ptp(vals))}
    out["freq_corr"] = [float(np.corrcoef(ref["freq_profile"], r["freq_profile"])[0, 1]) for r in regen]
    out["freq_maxabs_db"] = [float(np.abs(ref["freq_profile"] - r["freq_profile"]).max()) for r in regen]
    out["time_corr"] = [float(np.corrcoef(ref["time_profile"], r["time_profile"])[0, 1]) for r in regen]
    out["ks_per_sample_mean"] = [float(ks_2samp(ref["per_sample_mean"], r["per_sample_mean"]).statistic) for r in regen]
    if len(regen) > 1:
        out["ks_between_regen"] = [float(ks_2samp(regen[0]["per_sample_mean"], r["per_sample_mean"]).statistic)
                                   for r in regen[1:]]
    return out


def judge(c: dict[str, Any], tol_db: float = 0.5, corr_min: float = 0.99) -> str:
    if not c["cfg_equal"]:
        return "FAIL_L1"
    for k in ("mean", "std"):
        if c[k]["regen_range"] > tol_db:
            return "INCONCLUSIVE_BAND"
        lo, hi = min(c[k]["regen"]) - tol_db, max(c[k]["regen"]) + tol_db
        if not (abs(c[k]["delta_vs_regen_mean"]) <= tol_db and lo <= c[k]["dropbox"] <= hi):
            return f"FAIL_L2_{k}"
    if min(c["freq_corr"]) < corr_min:
        return "FAIL_L2_freq"
    return "PASS"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--dropbox-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_dropbox"))
    ap.add_argument("--work-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_repro/analyze/261204_a1"))
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--max-parallel", type=int, default=9)
    ap.add_argument("--python", type=str, default=sys.executable)
    args = ap.parse_args()

    if args.worker:
        run_worker(json.loads(args.worker))
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    specs = []
    for (scen, std, mcs, snr, mob) in DEFAULT_CONDITIONS:
        for r in range(args.replicates):
            wd = args.work_root / f"{scen}__{std}__{mcs.replace('/', '-')}__SNR{snr}__{mob}" / f"rep{r}"
            if (wd / "out").exists():
                raise FileExistsError(f"{wd}/out exists — refusing to overwrite a previous run")
            prepare_workdir(wd, args.dropbox_root)
            specs.append({"workdir": str(wd), "scenario": scen, "standard": std, "mcs": mcs, "snr": snr,
                          "mobility": mob, "rep": r, "hashseed": secrets.randbelow(2**32)})

    logger.info("launching %d workers (max %d parallel)", len(specs), args.max_parallel)
    with ThreadPoolExecutor(args.max_parallel) as ex:
        runs = list(ex.map(lambda s: launch(s, args.python), specs))
    for r in runs:
        logger.info("rc=%s %6.1fs %s rep%d hashseed=%d", r["rc"], r["sec"], r["standard"], r["rep"], r["hashseed"])
    failed = [r for r in runs if r["rc"] != 0]
    if failed:
        raise SystemExit(f"{len(failed)} worker(s) failed; see logs: {[r['log'] for r in failed]}")

    results = {}
    for (scen, std, mcs, snr, mob) in DEFAULT_CONDITIONS:
        key = f"{scen}|{std}|{mcs}|SNR{snr}|{mob}"
        ref_path = dropbox_file(args.dropbox_root, scen, std, mcs, snr, mob)
        ref_d = load(ref_path)
        reps = [r for r in runs if (r["scenario"], r["standard"], r["mcs"], r["snr"], r["mobility"]) == (scen, std, mcs, snr, mob)]
        regen_d = [load(find_output(Path(r["workdir"]))) for r in reps]
        assert all(set(d.keys()) == set(ref_d.keys()) for d in regen_d), "pkl key mismatch"
        c = compare(summarize(ref_d), [summarize(d) for d in regen_d],
                    ref_d["configuration"], [d["configuration"] for d in regen_d])
        c["verdict"] = judge(c)
        c["dropbox_file"] = str(ref_path)
        c["hashseeds"] = [r["hashseed"] for r in reps]
        results[key] = c

    out_json = args.work_root / "results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print("\n=== A1 summary (dB) ===")
    print(f"{'condition':45s} {'cfg':4s} {'mean DB / regen':>26s} {'std DB / regen':>24s} {'freq corr min':>13s} {'KS':>6s}  verdict")
    for key, c in results.items():
        m, s = c["mean"], c["std"]
        print(f"{key:45s} {str(c['cfg_equal'])[:4]:4s} "
              f"{m['dropbox']:8.3f} / {np.mean(m['regen']):8.3f}±{m['regen_range']/2:.3f} "
              f"{s['dropbox']:6.3f} / {np.mean(s['regen']):6.3f}±{s['regen_range']/2:.3f} "
              f"{min(c['freq_corr']):13.4f} {max(c['ks_per_sample_mean']):6.3f}  {c['verdict']}")
    print(f"\nfull results: {out_json}")


if __name__ == "__main__":
    main()
