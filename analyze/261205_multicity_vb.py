"""
Analysis: V-b follow-up — is the multi-city z-criterion failure a real mismatch or a σ-estimation artifact?
Date: 2026-12-05
Related progress log: docs/progress/261204_dropbox_v1_repro.md  (Step 3, V-b)

Problem:
    V-b (tools/compare_with_dropbox.py, K=2 seeds) on city_8 (process B), city_17 (C), city_19 (D, generated
    10 days later) x {QPSK 1/2, QAM64 3/4, 5G QAM256 3/4} x 21 conditions = 147 conditions/city:
    L1 100%, |Δmean| <= 0.15 dB, freq corr 100%, KS <= null p99 98-100%, BUT |z_mean| < 3 only 94.6 / 94.6 / 84.4%
    and z sd 2.19 / 1.81 / 3.00 (expected ~1). The tool pools σ per (city, std, SNR, mobility) over MCS:
    with K=2 and 2-3 MCS per group that is 2-3 dof -> z ~ t(2..3) (heavy tails, t(2) has infinite variance).
    Alternative explanation to rule out: a real difference (e.g. city_19 run with modified code).

Judgment Criteria (fixed before running this follow-up; the V-b verdict itself stays as reported):
    For each city, with σ estimated with adequate dof:
      (S1) σ pooled per (std, SNR, mobility) across the 3 cities (6-9 dof), and
      (S2) σ from city_0 V-a (K=3 seeds) for the SAME MCS subset, per (std, SNR, mobility) (6-9 dof x ...),
    |z_mean| < 3 and |z_std| < 3 for >= 95% of conditions under S2 (the independent reference), and
    the city's |Δmean| distribution is not worse than city_0's on the same subset:
      median and p95 of |Δmean| <= 1.5 x city_0's.
    Systematic-offset check: mean Δmean per (std) and per SNR within ±0.02 dB.
    REAL MISMATCH if a city fails S2 or the |Δmean| ratio, or shows a systematic offset; otherwise ARTIFACT.

Conclusion (run 2026-12-05):
    city_0 (same MCS subset, K=3): |Δmean| median 0.0085 dB, p95 0.0511 dB.
                 S1 |z|<3 mean/std   S2 |z|<3 mean/std   S2 z sd  |Δ| med/p95 (x city_0)  max offset
    city_8       0.959 / 0.959       0.898 / 0.884       2.07     1.10 / 1.45             0.0136 dB
    city_17      0.980 / 0.973       0.884 / 0.871       3.95     0.42 / 0.78             0.0034 dB
    city_19      0.966 / 0.966       0.891 / 0.884       4.20     1.25 / 1.34             0.0060 dB
    By the pre-registered rule (S2 >= 95%) every city is flagged "REAL MISMATCH?". However S2's premise —
    replicate σ transferable from city_0 — looks violated: city_17 has SMALLER deviations than city_0 yet fails
    S2 (z sd 3.95), which can only happen if its own replicate σ differs from city_0's. S1 (σ from the cities
    themselves, 6-9 dof), |Δmean| ratios and offsets (<= 0.014 dB) all pass.
    Decision: INVESTIGATE FURTHER — decisive test = K=5 seeds per city so each city has its own σ with 8-12 dof,
    judged by tools/compare_with_dropbox.py's unchanged criteria (run as V-b2).

    V-b2 outcome (2026-12-05, K=5, seeds 0-4; /scratch/namhyunk/lwm_spectro_repro/verify/compare_K5_city_*):
        city_8   |z_mean|<3 99.3%  |z_std|<3 96.6%  z sd 1.01  KS<=null 100%   max|Δmean| 0.139 dB  PASS
        city_17  |z_mean|<3 99.3%  |z_std|<3 100%   z sd 0.93  KS<=null 100%   max|Δmean| 0.084 dB  PASS
        city_19  |z_mean|<3 100%   |z_std|<3 98.6%  z sd 0.99  KS<=null 99.3%  max|Δmean| 0.083 dB  PASS
    -> the V-b failure was a σ-estimation artifact (K=2); "REAL MISMATCH?" from S2 rejected. ARTIFACT confirmed.

Usage:
    /scratch/$USER/envs/lwm-spectro-gen/bin/python -s -P analyze/261205_multicity_vb.py
"""

from __future__ import annotations

import collections
import glob
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp  # noqa: F401  (conda libstdc++ first)

DB = Path("/scratch/namhyunk/lwm_spectro_dropbox")
VER = Path("/scratch/namhyunk/lwm_spectro_repro/verify")
CITIES = {"city_0_newyork": [VER / f"city0_seed{s}" for s in (0, 1, 2)],
          "city_8_dallas": [VER / f"multicity_seed{s}" for s in (0, 1)],
          "city_17_seattle": [VER / f"multicity_seed{s}" for s in (0, 1)],
          "city_19_oklahoma": [VER / f"multicity_seed{s}" for s in (0, 1)]}
MCS = {"WiFi": ["QPSK_1/2", "QAM64_3/4"], "LTE": ["QPSK_1/2", "QAM64_3/4"], "5G": ["QPSK_1/2", "QAM64_3/4", "QAM256_3/4"]}
RATE = {"1/2": "rate1-2", "3/4": "rate3-4"}
SNRS, MOBS = [-5, 0, 5, 10, 15, 20, 25], ["static", "pedestrian", "vehicular"]


def stats(root: Path, city: str, std: str, mcs: str, snr: int, mob: str) -> tuple[float, float]:
    mod, rate = mcs.split("_")
    (p,) = glob.glob(str(root / city / std / mod / RATE[rate] / f"SNR{snr}dB" / mob / "*/*/*/*/spectrograms/*.pkl"))
    with open(p, "rb") as f:
        s = pickle.load(f)["spectrograms"]
    assert s.shape == (1000, 128, 128) and np.isfinite(s).all()
    return float(s.mean()), float(s.std())


def main() -> None:
    rows = []
    for city, roots in CITIES.items():
        for std, mlist in MCS.items():
            for mcs in mlist:
                for snr in SNRS:
                    for mob in MOBS:
                        ref = stats(DB, city, std, mcs, snr, mob)
                        reps = np.array([stats(r, city, std, mcs, snr, mob) for r in roots])  # [K, 2]
                        rows.append({"city": city, "std": std, "mcs": mcs, "snr": snr, "mob": mob, "K": len(roots),
                                     "db": ref, "gen": reps.mean(0).tolist(), "var": reps.var(0, ddof=1).tolist()})
        print("loaded", city, flush=True)

    def sigma(sel) -> dict:
        g = collections.defaultdict(list)
        for r in rows:
            if sel(r):
                g[(r["std"], r["snr"], r["mob"])].append(r["var"])
        return {k: np.sqrt(np.mean(v, axis=0)) for k, v in g.items()}  # [2] = (mean, std)

    s1 = sigma(lambda r: r["city"] != "city_0_newyork")   # pooled over the 3 verification cities
    s2 = sigma(lambda r: r["city"] == "city_0_newyork")   # independent reference: city_0, K=3
    c0 = [abs(r["db"][0] - r["gen"][0]) for r in rows if r["city"] == "city_0_newyork"]
    c0_med, c0_p95 = float(np.median(c0)), float(np.percentile(c0, 95))
    out = {"city_0_absdmean_median": c0_med, "city_0_absdmean_p95": c0_p95}
    print(f"\ncity_0 (same MCS subset, K=3): |Δmean| median {c0_med:.4f} dB, p95 {c0_p95:.4f} dB\n")
    print(f"{'city':18s} {'S1 |z|<3 mean/std':>18s} {'S2 |z|<3 mean/std':>18s} {'S2 z sd':>8s} {'|Δ| med':>8s} {'|Δ| p95':>8s} {'ratio':>11s}  offsets")
    for city in [c for c in CITIES if c != "city_0_newyork"]:
        rs = [r for r in rows if r["city"] == city]
        K = rs[0]["K"]
        res = {}
        for name, sig in (("S1", s1), ("S2", s2)):
            z = np.array([[(r["db"][i] - r["gen"][i]) / (sig[(r["std"], r["snr"], r["mob"])][i] * np.sqrt(1 + 1 / K))
                           for i in (0, 1)] for r in rs])
            res[name] = {"frac_mean": float(np.mean(np.abs(z[:, 0]) < 3)), "frac_std": float(np.mean(np.abs(z[:, 1]) < 3)),
                         "z_sd": float(z[:, 0].std())}
        d = np.array([r["db"][0] - r["gen"][0] for r in rs])
        med, p95 = float(np.median(np.abs(d))), float(np.percentile(np.abs(d), 95))
        off_std = {s: float(np.mean([r["db"][0] - r["gen"][0] for r in rs if r["std"] == s])) for s in MCS}
        off_snr = {n: float(np.mean([r["db"][0] - r["gen"][0] for r in rs if r["snr"] == n])) for n in SNRS}
        max_off = max(abs(v) for v in list(off_std.values()) + list(off_snr.values()))
        verdict = "ARTIFACT" if (res["S2"]["frac_mean"] >= 0.95 and res["S2"]["frac_std"] >= 0.95
                                 and med <= 1.5 * c0_med and p95 <= 1.5 * c0_p95 and max_off <= 0.02) else "REAL MISMATCH?"
        out[city] = {**res, "absdmean_median": med, "absdmean_p95": p95, "offset_by_std": off_std,
                     "offset_by_snr": off_snr, "max_offset": max_off, "verdict": verdict}
        print(f"{city:18s} {res['S1']['frac_mean']:8.3f}/{res['S1']['frac_std']:.3f} {res['S2']['frac_mean']:9.3f}/{res['S2']['frac_std']:.3f}"
              f" {res['S2']['z_sd']:8.2f} {med:8.4f} {p95:8.4f} {med / c0_med:5.2f}/{p95 / c0_p95:4.2f}  max|off| {max_off:.4f} dB -> {verdict}")
        print(f"{'':18s} offset by std: " + " ".join(f"{k} {v:+.4f}" for k, v in off_std.items())
              + " | by SNR: " + " ".join(f"{k}:{v:+.4f}" for k, v in off_snr.items()))
    (VER / "vb_followup.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {VER / 'vb_followup.json'}")


if __name__ == "__main__":
    main()
