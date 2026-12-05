"""
Analysis: H5 — the Dropbox run reused a channel_coding_cache built by pre-09-19 code
Date: 2026-12-04
Related progress log: docs/progress/261204_dropbox_v1_repro.md  (Step 1, A1b / H5)

Problem:
    A1 showed that the unmodified 67243db generator CRASHES for 5G rate<0.75 MCS when no
    ./channel_coding_cache exists: apply_5g_coding() segments ~3M bits into ~8176-8184-bit blocks,
    _find_valid_ldpc_k(seg_k+24 > 8192) returns 8192 and filler = 8192 - seg_k - 24 < 0
    (pure-Python bug, independent of Sionna). Yet Dropbox has those 5G files, generated 2025-09-23/24.
    The cache key is only (std, mod, rate) — not length. Code before 27336e6 (2025-09-19) coded only
    the first 2048*bits_per_symbol PRBS bits (no crash) and wrote the same cache filenames.
    H5: the 09-23 run hit caches written by pre-09-19 runs => short coded sequence, GNU Radio output
    tiled to ~12M samples (periodic TX). If true, a faithful regeneration must rebuild that cache.

    Steps:
      1. Build the pre-09-19 cache by running b057a5a's own SignalGenerator._generate_iq_sequence()
         (git worktree, fresh process) for all 22 MCS -> coding_cache_pre0919/*.pkl (+ sha256).
      2. With that cache, the 67243db 5G QPSK 1/2 path must run (cache hit) -> no crash.
      3. Re-run the A1 conditions (city_0, {WiFi,LTE,5G} QPSK 1/2, SNR10, static; K replicates)
         with the cache pre-seeded, compare to Dropbox and to the A1 "no cache" variant.

Judgment Criteria (fixed before running):
    H5 SUPPORTED if (a) no-cache 5G rate<0.75 crashes [A1: yes], (b) with pre-0919 cache all three
    conditions generate, and (c) the cached variant passes the A1 L2 smoke criteria for all three
    standards (|Δmean|,|Δstd| <= 0.5 dB, freq corr >= 0.99, within replicate range ± 0.5 dB).
    If both variants pass equally for WiFi/LTE, H5 rests on (a)+(b) (stats cannot discriminate).

Conclusion (run 2026-12-04, K=3, cache build PYTHONHASHSEED=399536691):
    Pre-0919 cache: 22 files, 4,096–22,293 coded bits (e.g. WiFi/LTE/5G QPSK 1/2 = 8,192), stored as
    (tf EagerTensor, float). With it, all 9 workers hit the cache and 5G no longer crashes.
    vs Dropbox (city_0, QPSK 1/2, SNR10, static):
        WiFi  mean -106.888 vs -106.903±0.004  std 8.506 vs 8.505  fcorr>=0.99995  KS 0.037-0.063  PASS
        LTE   mean -105.573 vs -105.588±0.009  std 8.417 vs 8.413  fcorr>=0.99998  KS 0.027-0.057  PASS
        5G    mean -103.051 vs -103.034±0.031  std 6.423 vs 6.408  fcorr>=0.99919  KS 0.039-0.045  PASS
    KS(Dropbox vs regen) is in the same range as KS(regen vs regen) = 0.020-0.049 -> indistinguishable.
    Timing evidence (city_0 save gaps): between-MCS 50-108 s vs within-MCS median 59 s (p95 72 s);
    long (~3M-bit) coding takes >19 min/MCS here -> every MCS hit the cache in the original run.
    Note: WiFi Δmean 0.015 dB is ~4x the K=3 half-range (0.004) — K=3 band too narrow; use larger K in A3.
    Decision: H5 ADOPT. A faithful v1 regeneration must rebuild the pre-0919 channel_coding_cache.
    (no_cache_A1 WiFi/LTE variant still running at write time — sensitivity comparison pending.)

Usage:
    /scratch/$USER/envs/lwm-spectro-gen/bin/python -s -P analyze/261204_coding_cache_h5.py --replicates 3
    ... --compare-only   # recompute the table (e.g. after the no-cache A1 workers finish)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import pickle
import secrets
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
# Preload conda's libstdc++ (via scipy) BEFORE anything unpickles the cache: cache pickles hold TF EagerTensors,
# and the pip TF wheel otherwise drags in /lib64/libstdc++ (no GLIBCXX_3.4.29) -> later scipy.stats import fails.
from scipy.stats import ks_2samp  # noqa: F401

logger = logging.getLogger("h5")
REPO = Path(__file__).resolve().parents[1]
PRE0919_COMMIT = "b057a5a"  # last commit before 27336e6 changed source_bits_needed; coding file identical since 1d25e42

ALL_MCS = {
    "WiFi": [("BPSK", "1/2"), ("QPSK", "1/2"), ("QPSK", "3/4"), ("QAM16", "1/2"), ("QAM16", "3/4"),
             ("QAM64", "2/3"), ("QAM64", "3/4"), ("QAM64", "5/6")],
    "LTE": [("QPSK", "1/3"), ("QPSK", "1/2"), ("QPSK", "3/4"), ("QAM16", "1/2"), ("QAM16", "3/4"),
            ("QAM64", "2/3"), ("QAM64", "3/4")],
    "5G": [("QPSK", "1/3"), ("QPSK", "1/2"), ("QAM16", "1/2"), ("QAM16", "3/4"), ("QAM64", "2/3"),
           ("QAM64", "3/4"), ("QAM256", "3/4")],
}


def load_a1():
    """Import the A1 script as a module (reuse its worker / compare / judge)."""
    p = REPO / "analyze" / "261204_smoke_regen_vs_dropbox.py"
    spec = importlib.util.spec_from_file_location("a1_smoke", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- step 1: cache builder (worker)
def build_cache_worker(worktree: str, workdir: str) -> None:
    """Run b057a5a's own _generate_iq_sequence for every MCS; it writes ./channel_coding_cache/*.pkl."""
    os.chdir(workdir)
    sys.path.insert(0, worktree)
    from fractions import Fraction
    from core.signal_generator import SignalGenerator  # b057a5a version

    gen = SignalGenerator()
    for std, mcs_list in ALL_MCS.items():
        gen.set_standard(std)
        for mod, rate in mcs_list:
            r = float(Fraction(rate))
            # target_length as the 09-2x pipeline would request (6160 * (1000+10)); only affects GNU Radio length
            gen._generate_iq_sequence(mod, r, 6160 * 1010, std)
            print(json.dumps({"built": f"{std}_{mod}_{rate}"}), flush=True)


def build_cache(python: str, out_dir: Path) -> dict:
    wt = out_dir.parent / f"wt_{PRE0919_COMMIT}"
    if not wt.exists():
        subprocess.check_call(["git", "-C", str(REPO), "worktree", "add", "--detach", str(wt), PRE0919_COMMIT])
    wd = out_dir.parent / "cache_build_workdir"
    wd.mkdir(parents=True, exist_ok=True)
    for name, target in {"source_material": wt / "source_material"}.items():
        if not (wd / name).exists():
            (wd / name).symlink_to(target)
    if (wd / "channel_coding_cache").exists():
        raise FileExistsError(f"{wd}/channel_coding_cache exists — refusing to reuse a previous build")
    env = dict(os.environ, PYTHONHASHSEED=str(secrets.randbelow(2**32)), CUDA_VISIBLE_DEVICES="",
               TF_CPP_MIN_LOG_LEVEL="2", OMP_NUM_THREADS="4")
    with open(wd / "build.log", "w") as fh:
        rc = subprocess.call([python, "-s", "-P", __file__, "--build-worker", str(wt), str(wd)],
                             stdout=fh, stderr=subprocess.STDOUT, env=env)
    if rc != 0:
        raise SystemExit(f"cache build failed (rc={rc}); see {wd/'build.log'}")
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"commit": PRE0919_COMMIT, "hashseed": env["PYTHONHASHSEED"], "files": {}}
    for p in sorted((wd / "channel_coding_cache").glob("*.pkl")):
        shutil.copy2(p, out_dir / p.name)
        with open(p, "rb") as f:
            bits, rate = pickle.load(f)
        bits = np.asarray(bits)
        manifest["files"][p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                     "n_coded_bits": int(bits.size), "actual_rate": float(rate)}
    assert len(manifest["files"]) == 22, f"expected 22 cache files, got {len(manifest['files'])}"
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# ---------------------------------------------------------------- evidence: save-time gaps in city_0
def timing_evidence(listing: Path) -> dict:
    """Gap between consecutive Dropbox file saves. A new MCS triggers signal generation (coding + GNU Radio).
    Long (~3M-bit) coding costs >10 min/MCS in our env; a cache hit costs seconds. If between-MCS gaps
    ~= within-MCS gaps, every MCS hit the cache in the original run."""
    import datetime as dt
    import statistics as st

    rows = []
    for line in listing.read_text().splitlines():
        size, d, t, p = line.split(maxsplit=3)
        rows.append((dt.datetime.strptime(f"{d} {t[:8]}", "%Y-%m-%d %H:%M:%S"), "/".join(p.split("/")[:3])))
    rows.sort()
    within, between = [], []
    for a, b in zip(rows, rows[1:]):
        gap = (b[0] - a[0]).total_seconds()
        (within if a[1] == b[1] else between).append(gap)
    return {"within_median_s": st.median(within), "within_p95_s": sorted(within)[int(0.95 * len(within))],
            "within_max_s": max(within), "between_n": len(between), "between_min_s": min(between),
            "between_max_s": max(between)}


# ---------------------------------------------------------------- step 3: regenerate with cache
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-worker", nargs=2, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--dropbox-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_dropbox"))
    ap.add_argument("--work-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_repro/analyze/261204_h5"))
    ap.add_argument("--a1-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_repro/analyze/261204_a1"))
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--python", type=str, default=sys.executable)
    ap.add_argument("--compare-only", action="store_true", help="skip build/regen; recompute comparison table")
    ap.add_argument("--city0-listing", type=Path, default=REPO / "docs" / "data" / "dropbox_listing_city0_20261204.txt")
    args = ap.parse_args()

    if args.build_worker:
        build_cache_worker(*args.build_worker)
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a1 = load_a1()
    te = timing_evidence(args.city0_listing)
    logger.info("timing evidence (city_0 save gaps): %s", te)
    cache_dir = args.work_root / "coding_cache_pre0919"
    if not args.compare_only:
        manifest = build_cache(args.python, cache_dir) if not cache_dir.exists() else json.loads((cache_dir / "manifest.json").read_text())
        logger.info("pre-0919 cache: %s", {k: v["n_coded_bits"] for k, v in manifest["files"].items()})
        regenerate(a1, args, cache_dir)
    compare_all(a1, args, te)


def regenerate(a1, args, cache_dir: Path) -> None:
    specs = []
    for (scen, std, mcs, snr, mob) in a1.DEFAULT_CONDITIONS:
        for r in range(args.replicates):
            wd = args.work_root / "regen" / f"{scen}__{std}__{mcs.replace('/', '-')}__SNR{snr}__{mob}" / f"rep{r}"
            if (wd / "out").exists():
                raise FileExistsError(f"{wd}/out exists — refusing to overwrite")
            a1.prepare_workdir(wd, args.dropbox_root)
            shutil.copytree(cache_dir, wd / "channel_coding_cache", ignore=shutil.ignore_patterns("manifest.json"))
            specs.append({"workdir": str(wd), "scenario": scen, "standard": std, "mcs": mcs, "snr": snr,
                          "mobility": mob, "rep": r, "hashseed": secrets.randbelow(2**32)})
    with ThreadPoolExecutor(9) as ex:
        runs = list(ex.map(lambda s: a1.launch(s, args.python), specs))
    for r in runs:
        logger.info("rc=%s %6.1fs %s rep%d", r["rc"], r["sec"], r["standard"], r["rep"])


def compare_all(a1, args, timing: dict) -> None:
    results = {"_timing_evidence": timing}
    for (scen, std, mcs, snr, mob) in a1.DEFAULT_CONDITIONS:
        key = f"{scen}|{std}|{mcs}|SNR{snr}|{mob}"
        ref_d = a1.load(a1.dropbox_file(args.dropbox_root, scen, std, mcs, snr, mob))
        ref = a1.summarize(ref_d)
        row = {}
        for variant, root in (("pre0919_cache", args.work_root / "regen"), ("no_cache_A1", args.a1_root)):
            cdir = root / f"{scen}__{std}__{mcs.replace('/', '-')}__SNR{snr}__{mob}"
            outs = []
            for rep in sorted(cdir.glob("rep*")):
                try:
                    outs.append(a1.load(a1.find_output(rep)))
                except AssertionError:
                    pass  # crashed replicate (e.g. no-cache 5G)
            if not outs:
                row[variant] = {"verdict": "NO_OUTPUT (generation crashed)"}
                continue
            c = a1.compare(ref, [a1.summarize(d) for d in outs], ref_d["configuration"], [d["configuration"] for d in outs])
            c["verdict"] = a1.judge(c)
            c["n_reps"] = len(outs)
            row[variant] = c
        results[key] = row

    (args.work_root / "results.json").write_text(json.dumps(results, indent=2))
    print("\n=== H5: Dropbox vs regenerated (dB) ===")
    print(f"{'condition':40s} {'variant':14s} {'n':>2s} {'mean DB / regen':>27s} {'std DB / regen':>24s} {'fcorr':>7s} {'KS':>6s} verdict")
    for key, row in results.items():
        if key.startswith("_"):
            continue
        for variant, c in row.items():
            if "mean" not in c:
                print(f"{key:40s} {variant:14s}  -  {c['verdict']}")
                continue
            m, s = c["mean"], c["std"]
            print(f"{key:40s} {variant:14s} {c['n_reps']:2d} {m['dropbox']:8.3f} / {np.mean(m['regen']):8.3f}±{m['regen_range']/2:.3f} "
                  f"{s['dropbox']:6.3f} / {np.mean(s['regen']):6.3f}±{s['regen_range']/2:.3f} {min(c['freq_corr']):7.4f} "
                  f"{max(c['ks_per_sample_mean']):6.3f} {c['verdict']}")


if __name__ == "__main__":
    main()
