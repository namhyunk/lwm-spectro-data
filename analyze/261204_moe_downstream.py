"""
Analysis: A4 — does the released LWM-Spectro MoE checkpoint behave the same on Dropbox vs regenerated data?
Date: 2026-12-04
Related progress log: docs/progress/261204_dropbox_v1_repro.md  (Step 1, A4)

Problem:
    A3 compares hand-picked statistics. The model the dataset was built for is a stronger, task-relevant
    probe: if regenerated spectrograms are distributionally equivalent, the released MoE checkpoint
    (wi-lab/lwm-spectro moe_checkpoint.pth; router top-1 over {LTE, WiFi, 5G} experts; task head =
    snr_mobility, 14 classes = 7 SNR x {pedestrian, vehicular}) must route and classify them the same way.

    Sources per city_0 condition: DB = Dropbox file, R0/R1 = A3 regenerated replicates 0/1.
    First N samples of each file (same sample indices => same TX start points across sources).

Judgment Criteria (fixed before running):
    (a) router tech accuracy (top-1 expert == true standard): |acc(DB) - acc(R0)| <= 1 %p overall,
        and per standard <= 2 %p.
    (b) task accuracy on pedestrian/vehicular conditions: |acc(DB) - acc(R0)| <= 2 %p overall.
    (c) per-condition predicted-label distributions: TVD(DB, R0) <= 99th pct of TVD(R0, R1) (null) for
        >= 95% of conditions.
    PASS iff (a), (b), (c).

Conclusion (run 2026-12-04 16:40-17:27, GPU RTX 5000 Ada, N=200/file, 462 conditions x {DB, R0, R1}):
    PASS.
    (a) router tech accuracy: ALL DB 99.957% / R0 99.963% / R1 99.971% (Δ 0.007 %p);
        WiFi 99.911/99.920, LTE 99.990/99.983, 5G 99.976/99.993 (all Δ < 0.02 %p)
    (b) snr_mobility accuracy (ped/veh): DB 94.20% / R0 94.13% / R1 94.09% (Δ 0.06 %p; R0-R1 0.04 %p)
    (c) TVD(DB,R0) <= null p99 (0.087) for 99.6% of conditions
    Decision: ADOPT — the released model cannot tell regenerated city_0 data from the Dropbox release.

Usage:
    /scratch/$USER/envs/jstsp26/bin/python -s -P analyze/261204_moe_downstream.py \
        --hf-root /scratch/$USER/deepsense_assets/tmp_agent4/spectro_shadow2/lwm-spectro --n 200
    (hf-root must contain moe_checkpoint.pth and models/{LTE,WiFi,5G}_models/lwm_epoch0_val0.0.pth -> experts/*.pth)
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger("a4")
SCENARIO = "city_0_newyork"
RATE_DIR = {"1/3": "rate1-3", "1/2": "rate1-2", "2/3": "rate2-3", "3/4": "rate3-4", "5/6": "rate5-6"}
SNRS = [-5, 0, 5, 10, 15, 20, 25]
MOBS = ["static", "pedestrian", "vehicular"]
ALL_MCS = {
    "WiFi": ["BPSK_1/2", "QPSK_1/2", "QPSK_3/4", "QAM16_1/2", "QAM16_3/4", "QAM64_2/3", "QAM64_3/4", "QAM64_5/6"],
    "LTE": ["QPSK_1/3", "QPSK_1/2", "QPSK_3/4", "QAM16_1/2", "QAM16_3/4", "QAM64_2/3", "QAM64_3/4"],
    "5G": ["QPSK_1/3", "QPSK_1/2", "QAM16_1/2", "QAM16_3/4", "QAM64_2/3", "QAM64_3/4", "QAM256_3/4"],
}


def cond_glob(root: Path, std: str, mcs: str, snr: int, mob: str) -> str:
    mod, rate = mcs.split("_")
    return str(root / std / mod / RATE_DIR[rate] / f"SNR{snr}dB" / mob / "**" / "spectrogram_6160samples_512FFT.pkl")


def load_first(path: str, n: int) -> np.ndarray:
    with open(path, "rb") as f:
        s = pickle.load(f)["spectrograms"][:n]  # [n, 128, 128] dB
    assert s.shape[1:] == (128, 128) and np.isfinite(s).all(), (path, s.shape)
    return s


def load_predictor(hf_root: Path):
    import torch
    sys.path.insert(0, str(hf_root))
    try:
        import mixture.train_top1_router  # noqa: F401
    except ModuleNotFoundError:  # HF repo ships it under MoE/ only
        sys.modules["mixture.train_top1_router"] = importlib.import_module("MoE.train_top1_router")
    from mixture.train_embedding_router import MoEPredictor
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return MoEPredictor.from_checkpoint(hf_root / "moe_checkpoint.pth", device=dev)


def run(pred, specs: np.ndarray, batch: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Return (routed expert comm label e.g. 'LTE' [n], predicted task class [n])."""
    import torch
    routes, classes = [], []
    for i in range(0, len(specs), batch):
        x = torch.from_numpy(specs[i:i + batch]).float()
        out = pred.predict(x, return_routing=True)
        classes += out["predicted_class"]
        routes += [r[0]["comm"] for r in out["routing"]]  # top-1 entry: {"expert", "comm", "weight"}
    return np.asarray(routes), np.asarray(classes)


def tvd(a: np.ndarray, b: np.ndarray, k: int = 14) -> float:
    pa = np.bincount(a, minlength=k) / len(a)
    pb = np.bincount(b, minlength=k) / len(b)
    return 0.5 * float(np.abs(pa - pb).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-root", type=Path, required=True)
    ap.add_argument("--dropbox-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_dropbox"))
    ap.add_argument("--a3-root", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_repro/analyze/261204_a3"))
    ap.add_argument("--out", type=Path, default=Path("/scratch/namhyunk/lwm_spectro_repro/analyze/261204_a4"))
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    pred = load_predictor(args.hf_root)
    tech_idx = dict(pred.comm_to_idx)
    label_to_idx = {v: k for k, v in pred.idx_to_label.items()}  # ('SNR10dB','pedestrian') -> idx
    # routing entry format check on one tiny batch
    import torch
    probe = pred.predict(torch.zeros(2, 128, 128), return_routing=True)["routing"][0]
    logger.info("routing entry example: %s", probe)

    rows = []
    for std, mcs_list in ALL_MCS.items():
        for mcs in mcs_list:
            for snr in SNRS:
                for mob in MOBS:
                    paths = {"DB": glob.glob(cond_glob(args.dropbox_root / SCENARIO, std, mcs, snr, mob), recursive=True)}
                    for r in (0, 1):
                        rep = args.a3_root / "regen" / f"{std}__{mcs.replace('/', '-')}" / f"rep{r}" / "out" / SCENARIO
                        paths[f"R{r}"] = glob.glob(cond_glob(rep, std, mcs, snr, mob), recursive=True)
                    if any(len(v) != 1 for v in paths.values()):
                        raise FileNotFoundError(f"missing file for {std} {mcs} SNR{snr} {mob}: { {k: len(v) for k, v in paths.items()} }")
                    res = {k: run(pred, load_first(v[0], args.n)) for k, v in paths.items()}
                    row = {"standard": std, "mcs": mcs, "snr": snr, "mobility": mob}
                    for k, (routes, classes) in res.items():
                        row[f"route_acc_{k}"] = float(np.mean(routes == std))
                        if mob != "static":
                            row[f"task_acc_{k}"] = float(np.mean(classes == label_to_idx[(f"SNR{snr}dB", mob)]))
                    row["tvd_DB_R0"] = tvd(res["DB"][1], res["R0"][1])
                    row["tvd_R0_R1"] = tvd(res["R0"][1], res["R1"][1])
                    rows.append(row)
            logger.info("done %s %s", std, mcs)

    def mean(key, sel=lambda r: True):
        v = [r[key] for r in rows if sel(r) and key in r]
        return float(np.mean(v)) if v else float("nan")

    null99 = float(np.percentile([r["tvd_R0_R1"] for r in rows], 99))
    route ={"ALL": {k: mean(f"route_acc_{k}") for k in ("DB", "R0", "R1")}}
    for s in ALL_MCS:
        route[s] = {k: mean(f"route_acc_{k}", lambda r, s=s: r["standard"] == s) for k in ("DB", "R0", "R1")}
    task = {k: mean(f"task_acc_{k}") for k in ("DB", "R0", "R1")}
    frac_c = float(np.mean([r["tvd_DB_R0"] <= null99 for r in rows]))
    crit_a = abs(route["ALL"]["DB"] - route["ALL"]["R0"]) <= 0.01 and all(abs(route[s]["DB"] - route[s]["R0"]) <= 0.02 for s in ALL_MCS)
    crit_b = abs(task["DB"] - task["R0"]) <= 0.02
    crit_c = frac_c >= 0.95
    summary = {"n_conditions": len(rows), "n_samples_per_file": args.n, "route_acc": route, "task_acc_ped_veh": task,
               "tvd_null_p99": null99, "frac_tvd_DB_R0_le_null": frac_c,
               "crit_a": crit_a, "crit_b": crit_b, "crit_c": crit_c, "PASS": bool(crit_a and crit_b and crit_c)}
    (args.out / "a4_summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "a4_conditions.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
