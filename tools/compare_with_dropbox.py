#!/usr/bin/env python3
"""Compare regenerated spectrograms with the Dropbox `LWM-Spectro-Data` (v1) release: L1 format + L2 statistics.

L1 (per condition): identical pkl keys, `configuration` dict, array shape and dtype.
L2 (per condition, generated replicates R_1..R_K = independent runs, e.g. different --seed):
    Δmean, Δstd (dB) vs the Dropbox file; frequency-profile Pearson correlation; KS statistic of the
    1000 per-sample means. With K >= 2: z = Δ / (σ * sqrt(1 + 1/K)), σ pooled over MCS per
    (city, standard, SNR, mobility); KS null = KS between replicates.
Verdict (same thresholds as analyze/261204_city0_sweep.py, A3):
    L1 100%; |Δmean| <= 0.5 dB for 100%; freq corr >= 0.99 for 100%;
    if K >= 2: |z_mean| < 3 and |z_std| < 3 for >= 95%, KS <= p99(KS null) for >= 95%.

Usage:
    python tools/compare_with_dropbox.py --dropbox-root /scratch/$USER/lwm_spectro_dropbox \
        --gen-roots runs/seed0 runs/seed1 runs/seed2 --cities city_0 --out runs/compare_city0
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import ks_2samp  # import scipy first (conda libstdc++), before anything that may pull TF

REPO = Path(__file__).resolve().parents[1]
logger = logging.getLogger("compare_with_dropbox")

ALL_CITIES = [
    "city_0_newyork", "city_1_losangeles", "city_2_chicago", "city_3_houston", "city_4_phoenix",
    "city_5_philadelphia", "city_6_miami", "city_7_sandiego", "city_8_dallas", "city_9_sanfrancisco",
    "city_10_austin", "city_11_santaclara", "city_12_fortworth", "city_13_columbus", "city_14_charlotte",
    "city_15_indianapolis", "city_16_sanfrancisco", "city_17_seattle", "city_18_denver", "city_19_oklahoma",
]
ALL_MCS = {
    "WiFi": ["BPSK_1/2", "QPSK_1/2", "QPSK_3/4", "QAM16_1/2", "QAM16_3/4", "QAM64_2/3", "QAM64_3/4", "QAM64_5/6"],
    "LTE": ["QPSK_1/3", "QPSK_1/2", "QPSK_3/4", "QAM16_1/2", "QAM16_3/4", "QAM64_2/3", "QAM64_3/4"],
    "5G": ["QPSK_1/3", "QPSK_1/2", "QAM16_1/2", "QAM16_3/4", "QAM64_2/3", "QAM64_3/4", "QAM256_3/4"],
}
RATE_DIR = {"1/3": "rate1-3", "1/2": "rate1-2", "2/3": "rate2-3", "3/4": "rate3-4", "5/6": "rate5-6"}
SNRS = [-5, 0, 5, 10, 15, 20, 25]
MOBS = ["static", "pedestrian", "vehicular"]


def resolve_cities(names: List[str]) -> List[str]:
    if not names or names == ["all"]:
        return list(ALL_CITIES)
    out = []
    for n in names:
        hits = [c for c in ALL_CITIES if c == n or c.startswith(n.rstrip("_") + "_")]
        if len(hits) != 1:
            raise SystemExit(f"city {n!r} matches {hits or 'nothing'}")
        out.append(hits[0])
    return out


def find_file(root: Path, city: str, std: str, mcs: str, snr: int, mob: str) -> Optional[Path]:
    mod, rate = mcs.split("_")
    pat = (root / city / std / mod / RATE_DIR[rate] / f"SNR{snr}dB" / mob / "win384_ovlp288" / "6160samples" /
           "512FFT" / "*" / "spectrograms" / "spectrogram_6160samples_512FFT.pkl")
    hits = sorted(glob.glob(str(pat)))
    if len(hits) > 1:
        raise RuntimeError(f"{len(hits)} files (several timestamps) for {pat}")
    return Path(hits[0]) if hits else None


def summarize(d: dict) -> dict:
    s = d["spectrograms"]  # [N, 128 freq, 128 time] dB
    assert s.ndim == 3 and s.shape[1:] == (128, 128), s.shape
    assert np.isfinite(s).all(), "non-finite spectrogram values"
    psm = s.mean(axis=(1, 2))
    return {"mean": float(s.mean()), "std": float(s.std()), "max": float(s.max()),
            "freq": s.mean(axis=(0, 2)).astype(np.float64), "psm": psm.astype(np.float64)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dropbox-root", type=Path, required=True)
    ap.add_argument("--gen-roots", type=Path, nargs="+", required=True, help="one or more regenerated output roots")
    ap.add_argument("--cities", nargs="+", default=["all"])
    ap.add_argument("--standards", nargs="+", default=list(ALL_MCS))
    ap.add_argument("--mcs", nargs="+", default=None, help="e.g. QPSK_1/2 (default: all of each standard)")
    ap.add_argument("--snr", nargs="+", type=int, default=SNRS)
    ap.add_argument("--mobility", nargs="+", default=MOBS)
    ap.add_argument("--out", type=Path, required=True, help="directory for compare_conditions.csv / compare_summary.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    for city in resolve_cities(args.cities):
        for std in args.standards:
            for mcs in [m for m in ALL_MCS[std] if args.mcs is None or m in args.mcs]:
                for snr in args.snr:
                    for mob in args.mobility:
                        ref_p = find_file(args.dropbox_root, city, std, mcs, snr, mob)
                        gen_ps = [find_file(r, city, std, mcs, snr, mob) for r in args.gen_roots]
                        row = {"city": city, "standard": std, "mcs": mcs, "snr": snr, "mobility": mob}
                        if ref_p is None or any(p is None for p in gen_ps):
                            row["missing"] = "dropbox" if ref_p is None else "generated"
                            rows.append(row)
                            continue
                        with open(ref_p, "rb") as f:
                            ref_d = pickle.load(f)
                        gens = []
                        for p in gen_ps:
                            with open(p, "rb") as f:
                                gens.append(pickle.load(f))
                        row["l1_ok"] = all(set(g) == set(ref_d) and g["configuration"] == ref_d["configuration"]
                                           and g["spectrograms"].shape == ref_d["spectrograms"].shape
                                           and g["spectrograms"].dtype == ref_d["spectrograms"].dtype for g in gens)
                        ref, ss = summarize(ref_d), [summarize(g) for g in gens]
                        for k in ("mean", "std", "max"):
                            v = np.array([s[k] for s in ss])
                            row[f"{k}_db"], row[f"{k}_gen"] = ref[k], float(v.mean())
                            row[f"{k}_var"] = float(v.var(ddof=1)) if len(v) > 1 else float("nan")
                        row["dmean"] = row["mean_db"] - row["mean_gen"]
                        row["freq_corr_min"] = min(float(np.corrcoef(ref["freq"], s["freq"])[0, 1]) for s in ss)
                        row["ks"] = float(np.mean([ks_2samp(ref["psm"], s["psm"]).statistic for s in ss]))
                        row["_ks_null"] = [float(ks_2samp(ss[i]["psm"], ss[j]["psm"]).statistic)
                                           for i in range(len(ss)) for j in range(i + 1, len(ss))]
                        rows.append(row)
            logger.info("compared %s %s", city, std)

    ok = [r for r in rows if "missing" not in r]
    K = len(args.gen_roots)
    if K >= 2:
        groups: Dict[tuple, list] = {}
        for r in ok:
            groups.setdefault((r["city"], r["standard"], r["snr"], r["mobility"]), []).append(r)
        for rs in groups.values():
            for k in ("mean", "std", "max"):
                sd = float(np.sqrt(np.nanmean([r[f"{k}_var"] for r in rs])))
                for r in rs:
                    r[f"z_{k}"] = (r[f"{k}_db"] - r[f"{k}_gen"]) / (sd * np.sqrt(1 + 1 / K)) if sd > 0 else float("nan")
        ks_null_all = [x for r in ok for x in r["_ks_null"]]
        ks_p99 = float(np.percentile(ks_null_all, 99))
    summary = {
        "n_conditions": len(rows), "n_missing": len(rows) - len(ok), "replicates": K,
        "L1_frac": float(np.mean([r["l1_ok"] for r in ok])) if ok else None,
        "abs_dmean_le_0.5dB_frac": float(np.mean([abs(r["dmean"]) <= 0.5 for r in ok])) if ok else None,
        "max_abs_dmean_db": float(max(abs(r["dmean"]) for r in ok)) if ok else None,
        "freq_corr_ge_0.99_frac": float(np.mean([r["freq_corr_min"] >= 0.99 for r in ok])) if ok else None,
    }
    if K >= 2 and ok:
        summary.update({
            "abs_z_mean_lt3_frac": float(np.mean([abs(r["z_mean"]) < 3 for r in ok])),
            "abs_z_std_lt3_frac": float(np.mean([abs(r["z_std"]) < 3 for r in ok])),
            "abs_z_max_lt3_frac": float(np.mean([abs(r["z_max"]) < 3 for r in ok])),  # reported, not in PASS
            "z_mean_mean_sd": [float(np.nanmean([r["z_mean"] for r in ok])), float(np.nanstd([r["z_mean"] for r in ok]))],
            "ks_le_null_p99_frac": float(np.mean([r["ks"] <= ks_p99 for r in ok])), "ks_null_p99": ks_p99,
        })
    passed = bool(ok) and summary["n_missing"] == 0 and summary["L1_frac"] == 1.0 \
        and summary["abs_dmean_le_0.5dB_frac"] == 1.0 and summary["freq_corr_ge_0.99_frac"] == 1.0
    if K >= 2 and ok:
        passed = passed and summary["abs_z_mean_lt3_frac"] >= 0.95 and summary["abs_z_std_lt3_frac"] >= 0.95 \
            and summary["ks_le_null_p99_frac"] >= 0.95
    summary["PASS"] = passed

    cols = ["city", "standard", "mcs", "snr", "mobility", "missing", "l1_ok", "mean_db", "mean_gen", "dmean", "z_mean",
            "std_db", "std_gen", "z_std", "max_db", "max_gen", "z_max", "freq_corr_min", "ks"]
    with open(args.out / "compare_conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (args.out / "compare_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
