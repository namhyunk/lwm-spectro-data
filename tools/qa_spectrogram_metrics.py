#!/usr/bin/env python3
"""Quick QA metrics for generated spectrogram pickles."""

import argparse
import pickle
from pathlib import Path
import numpy as np


def estimate_metrics(spec_db: np.ndarray, freq_res_hz: float) -> dict:
    # Convert to linear power
    power = np.power(10.0, spec_db / 10.0)
    flat = power.ravel()
    p95 = np.percentile(flat, 95)
    p5 = np.percentile(flat, 5)
    est_snr_db = 10.0 * np.log10((p95 + 1e-12) / (p5 + 1e-12))

    time_bins = spec_db.shape[1]
    preamble_cols = max(1, min(4, time_bins // 8))
    preamble_power = np.mean(power[:, :preamble_cols])
    payload_power = np.mean(power[:, preamble_cols:]) if preamble_cols < time_bins else preamble_power
    preamble_ratio_db = 10.0 * np.log10((preamble_power + 1e-12) / (payload_power + 1e-12))

    peak_indices = np.argmax(power, axis=0)
    freq_offsets_hz = (peak_indices - spec_db.shape[0] / 2) * freq_res_hz
    doppler_span_hz = float(freq_offsets_hz.max() - freq_offsets_hz.min())

    return {
        "est_snr_db": float(est_snr_db),
        "preamble_ratio_db": float(preamble_ratio_db),
        "doppler_span_hz": doppler_span_hz,
    }


def analyze_file(path: Path, sample_limit: int) -> dict:
    with path.open("rb") as f:
        data = pickle.load(f)

    specs = data["spectrograms"]
    config = data.get("configuration", {})
    freq_res_hz = config.get("freq_resolution_hz")
    if freq_res_hz is None:
        raise ValueError(f"Missing freq_resolution_hz in configuration for {path}")

    num_samples = specs.shape[0]
    step = max(1, num_samples // sample_limit) if num_samples > sample_limit else 1
    indices = range(0, num_samples, step)

    snrs = []
    preambles = []
    dopplers = []

    for idx in indices:
        metrics = estimate_metrics(specs[idx], freq_res_hz)
        snrs.append(metrics["est_snr_db"])
        preambles.append(metrics["preamble_ratio_db"])
        dopplers.append(metrics["doppler_span_hz"])

    return {
        "file": str(path),
        "config_snr_db": config.get("snr"),
        "mean_est_snr_db": float(np.mean(snrs)),
        "std_est_snr_db": float(np.std(snrs)),
        "mean_preamble_ratio_db": float(np.mean(preambles)),
        "mean_doppler_span_hz": float(np.mean(dopplers)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute QA metrics for spectrogram pickles.")
    parser.add_argument("pattern", help="Glob pattern for spectrogram .pkl files")
    parser.add_argument("--limit", type=int, default=32, help="Max samples to analyze per file")
    args = parser.parse_args()

    paths = sorted(Path().glob(args.pattern))
    if not paths:
        raise SystemExit(f"No files match pattern: {args.pattern}")

    for path in paths:
        stats = analyze_file(path, args.limit)
        print(
            f"{stats['file']}: config_snr={stats['config_snr_db']} dB, "
            f"est_snr={stats['mean_est_snr_db']:.2f}±{stats['std_est_snr_db']:.2f} dB, "
            f"preamble_ratio={stats['mean_preamble_ratio_db']:.2f} dB, "
            f"doppler_span={stats['mean_doppler_span_hz'] / 1e3:.1f} kHz"
        )


if __name__ == "__main__":
    main()
