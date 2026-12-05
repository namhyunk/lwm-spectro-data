"""
Analysis: A3 — full city_0 sweep (462 conditions) regenerated with the v1 configuration vs Dropbox
Date: 2026-12-04
Related progress log: docs/progress/261204_dropbox_v1_repro.md  (Step 1, A3)

Problem:
    A1b/H5 showed L2 agreement for 3 conditions when the original 67243db pipeline is run with the
    rebuilt pre-0919 channel_coding_cache. Does this hold for ALL 22 MCS x 7 SNR x 3 mobility = 462
    conditions of city_0_newyork?

    Method: one worker per (standard, MCS) and replicate, executing the original create_multi_city_dataset()
    with ONLY scenarios / standards / MCS-filter patched (SNR and mobility loops untouched => same loop
    order as the original run). Each worker is a fresh process with a recorded PYTHONHASHSEED and its own
    copy of the pre-0919 cache (analyze/261204_coding_cache_h5.py, coding_cache_pre0919/).

Judgment Criteria (fixed before running):
    L1 : 462/462 regenerated files have identical pkl keys, `configuration` dict, shape/dtype as Dropbox.
    L2 : (i)  |Δmean| <= 0.5 dB for 100% of conditions;
         (ii) z = Δ / (σ_g * sqrt(1 + 1/K)), σ_g = pooled within-condition replicate SD per group
              g = (standard, mobility); |z| < 3 for >= 95% of conditions, separately for mean and std;
         (iii) frequency-profile Pearson corr >= 0.99 for 100% of conditions;
         (iv) KS(Dropbox vs regen, per-sample means) <= 99th pct of KS(regen vs regen) in the group
              for >= 95% of conditions.
    PASS iff L1 and all of L2 (i)-(iv). Otherwise list failing conditions and INVESTIGATE.

Conclusion (run 2026-12-04 15:15-16:38, K=3, 66 workers, 0 failures):
    PASS. L1 462/462 identical (keys, configuration, shape/dtype).
    (i) |Δmean| <= 0.5 dB: 100% (max |Δmean| 0.143 dB, 5G QAM16 3/4 SNR10 ped)
    (ii) |z_mean| < 3: 99.4% (3/462), |z_std| < 3: 98.9% (5/462)
    (iii) freq corr >= 0.99: 100%;  (iv) KS <= null p99: 99.8%
    Group means of Δmean: WiFi |·| <= 0.001 dB, LTE <= 0.002, 5G <= 0.006 (no bias); z_mean overall mean -0.023, sd 0.934.
    The few |z| >= 3 cluster at SNR 25 because σ was pooled across SNR (z sd 1.41 at SNR25 vs 0.61 at SNR<=5);
    signs are mixed (e.g. LTE QAM16 1/2 SNR25: static -2.8, ped +1.8, veh -4.6) -> heteroscedasticity, not a
    systematic difference. Robustness (σ pooled per standard x SNR x mobility, added post hoc): |z2|<3 97.8% / 98.9%,
    z2 mean -0.035, sd 1.07.
    Decision: ADOPT — city_0 regenerated with (67243db core + pinned env + Dropbox deepmimo_cache + pre-0919 coding
    cache) is statistically indistinguishable from the Dropbox release (L2).

Usage:
    /scratch/$USER/envs/lwm-spectro-gen/bin/python -s -P analyze/261204_city0_sweep.py --replicates 3 --max-parallel 20
    ... --compare-only
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import logging
import os
import secrets
import shutil
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp  # preload conda libstdc++ before any TF import (see H5 script)

logger = logging.getLogger("a3")
REPO = Path(__file__).resolve().parents[1]
SCENARIO = "city_0_newyork"
RATE_DIR = {"1/3": "rate1-3", "1/2": "rate1-2", "2/3": "rate2-3", "3/4": "rate3-4", "5/6": "rate5-6"}
SNRS = [-5, 0, 5, 10, 15, 20, 25]
MOBS = ["static", "pedestrian", "vehicular"]
PATCH_TARGETS = {
    'scenarios = ["city_0_newyork", "city_1_losangeles", "city_2_chicago", "city_3_houston", "city_4_phoenix"]': "scenarios = {scenarios!r}",
    'standards = ["WiFi", "LTE", "5G"]': "standards = {standards!r}",
    "for config in mcs_configs:": "for config in [c for c in mcs_configs if c.mcs_name == {mcs!r}]:",
}


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "analyze" / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------ worker
def run_worker(spec: dict) -> None:
    os.chdir(spec["workdir"])
    sys.path.insert(0, str(REPO))
    src_path = REPO / "core" / "receiver_pipeline.py"
    # The branch refactored receiver_pipeline.py after this analysis; patch the ORIGINAL source (67243db).
    import subprocess
    src = subprocess.check_output(["git", "-C", str(REPO), "show", "67243db:core/receiver_pipeline.py"], text=True)
    a1 = _load("a1_smoke", "261204_smoke_regen_vs_dropbox.py")
    vals = {"scenarios": [SCENARIO], "standards": [spec["standard"]], "mcs": a1.mcs_internal_name(spec["mcs"])}
    for target, repl in PATCH_TARGETS.items():
        assert src.count(target) == 1, f"patch target not unique: {target!r}"
        src = src.replace(target, repl.format(**vals))
    import core  # noqa: F401
    mod = types.ModuleType("core.receiver_pipeline")
    mod.__file__, mod.__package__ = str(src_path), "core"
    sys.modules["core.receiver_pipeline"] = mod
    exec(compile(src, str(src_path), "exec"), mod.__dict__)
    t0 = time.time()
    mod.create_multi_city_dataset()
    print(json.dumps({"worker_done_sec": time.time() - t0}))


def launch(spec: dict, python: str) -> dict:
    env = dict(os.environ, PYTHONHASHSEED=str(spec["hashseed"]), LS_SPECTROGRAM_DIR=str(Path(spec["workdir"]) / "out"),
               OMP_NUM_THREADS="1", TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1",
               TF_CPP_MIN_LOG_LEVEL="2", CUDA_VISIBLE_DEVICES="")
    t0 = time.time()
    with open(Path(spec["workdir"]) / "worker.log", "w") as fh:
        rc = subprocess_call([python, "-s", "-P", __file__, "--worker", json.dumps(spec)], fh, env)
    return {**spec, "rc": rc, "sec": round(time.time() - t0, 1)}


def subprocess_call(cmd, fh, env) -> int:
    import subprocess
    return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)


# ------------------------------------------------------------------------------------------ compare
def regen_file(rep_dir: Path, std: str, mcs: str, snr: int, mob: str) -> Path | None:
    mod, rate = mcs.split("_")
    pat = (rep_dir / "out" / SCENARIO / std / mod / RATE_DIR[rate] / f"SNR{snr}dB" / mob / "**" / "spectrogram_6160samples_512FFT.pkl")
    hits = glob.glob(str(pat), recursive=True)
    return Path(hits[0]) if len(hits) == 1 else None


def compare_all(args, a1, h5) -> None:
    rows = []
    for std, mcs_list in h5.ALL_MCS.items():
        for mod, rate in mcs_list:
            mcs = f"{mod}_{rate}"
            wroot = args.work_root / "regen" / f"{std}__{mcs.replace('/', '-')}"
            reps = sorted(wroot.glob("rep*"))
            for snr in SNRS:
                for mob in MOBS:
                    ref_d = a1.load(a1.dropbox_file(args.dropbox_root, SCENARIO, std, mcs, snr, mob))
                    ref = a1.summarize(ref_d)
                    outs = [regen_file(r, std, mcs, snr, mob) for r in reps]
                    outs = [a1.load(p) for p in outs if p is not None]
                    row = {"standard": std, "mcs": mcs, "snr": snr, "mobility": mob, "n_reps": len(outs)}
                    if not outs:
                        row["missing"] = True
                        rows.append(row)
                        continue
                    sums = [a1.summarize(d) for d in outs]
                    row["l1_ok"] = all(set(d) == set(ref_d) and d["configuration"] == ref_d["configuration"]
                                       and d["spectrograms"].shape == ref_d["spectrograms"].shape
                                       and d["spectrograms"].dtype == ref_d["spectrograms"].dtype for d in outs)
                    for k in ("mean", "std", "max"):
                        v = np.array([s[k] for s in sums])
                        row[f"{k}_db"], row[f"{k}_regen"], row[f"{k}_var"] = ref[k], float(v.mean()), float(v.var(ddof=1)) if len(v) > 1 else np.nan
                    row["freq_corr_min"] = min(float(np.corrcoef(ref["freq_profile"], s["freq_profile"])[0, 1]) for s in sums)
                    row["ks_db_vs_regen"] = float(np.mean([ks_2samp(ref["per_sample_mean"], s["per_sample_mean"]).statistic for s in sums]))
                    row["ks_regen_pairs"] = [float(ks_2samp(sums[i]["per_sample_mean"], sums[j]["per_sample_mean"]).statistic)
                                             for i in range(len(sums)) for j in range(i + 1, len(sums))]
                    rows.append(row)
        logger.info("compared %s", std)

    K = args.replicates
    ok = [r for r in rows if not r.get("missing")]
    groups: dict = {}
    for r in ok:
        groups.setdefault((r["standard"], r["mobility"]), []).append(r)
    for g, rs in groups.items():
        for k in ("mean", "std"):
            sd = float(np.sqrt(np.nanmean([r[f"{k}_var"] for r in rs])))
            for r in rs:
                r[f"{k}_sd_pooled"] = sd
                r[f"{k}_z"] = (r[f"{k}_db"] - r[f"{k}_regen"]) / (sd * np.sqrt(1 + 1 / K))
        ks_null = np.percentile([x for r in rs for x in r["ks_regen_pairs"]], 99) if any(r["ks_regen_pairs"] for r in rs) else np.nan
        for r in rs:
            r["ks_null_p99"] = float(ks_null)

    n = len(ok)
    crit = {
        "missing_conditions": len(rows) - n,
        "L1_all": all(r["l1_ok"] for r in ok) and n == 462,
        "i_abs_mean_le_0.5dB_frac": float(np.mean([abs(r["mean_db"] - r["mean_regen"]) <= 0.5 for r in ok])),
        "ii_mean_absz_lt3_frac": float(np.mean([abs(r["mean_z"]) < 3 for r in ok])),
        "ii_std_absz_lt3_frac": float(np.mean([abs(r["std_z"]) < 3 for r in ok])),
        "iii_freqcorr_ge_0.99_frac": float(np.mean([r["freq_corr_min"] >= 0.99 for r in ok])),
        "iv_ks_le_null_frac": float(np.mean([r["ks_db_vs_regen"] <= r["ks_null_p99"] for r in ok])),
    }
    crit["PASS"] = bool(crit["L1_all"] and crit["i_abs_mean_le_0.5dB_frac"] == 1.0 and crit["ii_mean_absz_lt3_frac"] >= 0.95
                        and crit["ii_std_absz_lt3_frac"] >= 0.95 and crit["iii_freqcorr_ge_0.99_frac"] == 1.0
                        and crit["iv_ks_le_null_frac"] >= 0.95)

    # Robustness (added after run 1, NOT part of the pre-registered verdict): replicate variance grows with SNR,
    # so pool σ per (standard, SNR, mobility) across MCS instead of per (standard, mobility).
    g2: dict = {}
    for r in ok:
        g2.setdefault((r["standard"], r["snr"], r["mobility"]), []).append(r)
    for rs in g2.values():
        for k in ("mean", "std"):
            sd2 = float(np.sqrt(np.nanmean([r[f"{k}_var"] for r in rs])))
            for r in rs:
                r[f"{k}_z2"] = (r[f"{k}_db"] - r[f"{k}_regen"]) / (sd2 * np.sqrt(1 + 1 / K))
    crit["robust_mean_absz2_lt3_frac"] = float(np.mean([abs(r["mean_z2"]) < 3 for r in ok]))
    crit["robust_std_absz2_lt3_frac"] = float(np.mean([abs(r["std_z2"]) < 3 for r in ok]))
    crit["robust_z2_mean_sd"] = [float(np.mean([r["mean_z2"] for r in ok])), float(np.std([r["mean_z2"] for r in ok]))]

    out_csv = args.work_root / "a3_conditions.csv"
    cols = ["standard", "mcs", "snr", "mobility", "n_reps", "l1_ok", "mean_db", "mean_regen", "mean_var", "mean_z", "mean_z2",
            "std_db", "std_regen", "std_var", "std_z", "std_z2", "max_db", "max_regen", "freq_corr_min", "ks_db_vs_regen", "ks_null_p99"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(ok)
    (args.work_root / "a3_summary.json").write_text(json.dumps(crit, indent=2))

    print("\n=== A3 city_0 sweep: criteria ===")
    for k, v in crit.items():
        print(f"  {k:28s} {v}")
    print("\n=== per (standard, mobility): Δmean [dB] mean/maxabs, |z|>=3 count ===")
    for g, rs in sorted(groups.items()):
        d = np.array([r["mean_db"] - r["mean_regen"] for r in rs])
        print(f"  {g[0]:4s} {g[1]:10s} n={len(rs):3d}  Δmean {d.mean():+.3f}/{np.abs(d).max():.3f}  σ_pooled {rs[0]['mean_sd_pooled']:.3f}"
              f"  |z_mean|>=3: {sum(abs(r['mean_z']) >= 3 for r in rs)}  |z_std|>=3: {sum(abs(r['std_z']) >= 3 for r in rs)}")
    worst = sorted(ok, key=lambda r: -abs(r["mean_z"]))[:8]
    print("\n=== worst |z_mean| ===")
    for r in worst:
        print(f"  {r['standard']:4s} {r['mcs']:9s} SNR{r['snr']:>3d} {r['mobility']:10s} Δ={r['mean_db'] - r['mean_regen']:+.3f} z={r['mean_z']:+.2f} "
              f"z_std={r['std_z']:+.2f} fcorr={r['freq_corr_min']:.4f} KS={r['ks_db_vs_regen']:.3f}/{r['ks_null_p99']:.3f}")
    print(f"\nper-condition table: {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--dropbox-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_dropbox"))
    ap.add_argument("--work-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_repro/analyze/261204_a3"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_repro/analyze/261204_h5/coding_cache_pre0919"))
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--max-parallel", type=int, default=20)
    ap.add_argument("--python", type=str, default=sys.executable)
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()
    if args.worker:
        run_worker(json.loads(args.worker))
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a1 = _load("a1_smoke", "261204_smoke_regen_vs_dropbox.py")
    h5 = _load("h5_cache", "261204_coding_cache_h5.py")
    if not args.compare_only:
        specs = []
        for r in range(args.replicates):          # replicate-major order: rep0 of every MCS finishes first
            for std, mcs_list in h5.ALL_MCS.items():
                for mod, rate in mcs_list:
                    mcs = f"{mod}_{rate}"
                    wd = args.work_root / "regen" / f"{std}__{mcs.replace('/', '-')}" / f"rep{r}"
                    if (wd / "out").exists():
                        raise FileExistsError(f"{wd}/out exists — refusing to overwrite")
                    a1.prepare_workdir(wd, args.dropbox_root)
                    shutil.copytree(args.cache_dir, wd / "channel_coding_cache", ignore=shutil.ignore_patterns("manifest.json"))
                    specs.append({"workdir": str(wd), "standard": std, "mcs": mcs, "rep": r, "hashseed": secrets.randbelow(2**32)})
        (args.work_root / "specs.json").write_text(json.dumps(specs, indent=2))
        logger.info("launching %d workers (max %d parallel)", len(specs), args.max_parallel)
        with ThreadPoolExecutor(args.max_parallel) as ex:
            runs = list(ex.map(lambda s: launch(s, args.python), specs))
        (args.work_root / "runs.json").write_text(json.dumps(runs, indent=2))
        bad = [r for r in runs if r["rc"] != 0]
        if bad:
            raise SystemExit(f"{len(bad)} worker(s) failed: {[(r['standard'], r['mcs'], r['rep']) for r in bad]}")
    compare_all(args, a1, h5)


if __name__ == "__main__":
    main()
