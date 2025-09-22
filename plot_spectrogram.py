#!/usr/bin/env python3
"""Quick spectrogram visualiser for ls_data outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np

try:
    from core.paths import get_spectrogram_base_dir
except Exception:  # pragma: no cover - fallback when module unavailable
    get_spectrogram_base_dir = None  # type: ignore

DEFAULT_BASE_CANDIDATES = [
    Path('D:/Namhyun/lwm_data'),
    Path('/mnt/d/Namhyun/lwm_data'),
]


def resolve_base_dir() -> Path:
    if get_spectrogram_base_dir is not None:
        base = Path(get_spectrogram_base_dir())
        if base.exists():
            return base
    for cand in DEFAULT_BASE_CANDIDATES:
        if cand.exists():
            return cand
    return Path.cwd()


def locate_target(route_str: str, base_dir: Path) -> Path:
    candidate = Path(route_str)
    if candidate.exists():
        return candidate.resolve()
    candidate = (base_dir / route_str).resolve()
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not resolve path: {route_str}")


def find_pickle(path: Path) -> Path:
    if path.is_file():
        return path
    matches = sorted(path.rglob('*.pkl'))
    if not matches:
        raise FileNotFoundError(f"No .pkl file found under {path}")
    return matches[0]


def load_spectrogram(path: Path, index: int, average: bool) -> tuple[np.ndarray, dict]:
    with path.open('rb') as f:
        payload = pickle.load(f)
    specs = np.asarray(payload['spectrograms'])
    cfg = payload.get('configuration', {})
    if average:
        img = specs.mean(axis=0)
        label = 'Mean'
    else:
        if not (0 <= index < specs.shape[0]):
            raise IndexError(f'Index {index} out of range (0..{specs.shape[0]-1})')
        img = specs[index]
        label = f'Index {index}'
    return img, cfg | {'label': label}


def main() -> None:
    parser = argparse.ArgumentParser(description='Plot spectrogram pickle outputs from ls_data.')
    parser.add_argument('--route', required=True, help='Absolute or relative path to file/folder.')
    parser.add_argument('--index', type=int, default=0, help='Sample index inside pickle (default: 0).')
    parser.add_argument('--average', action='store_true', help='Plot the mean over all samples instead of a single index.')
    parser.add_argument('--save', type=Path, help='If set, save the figure to this path instead of opening a window.')
    args = parser.parse_args()

    base_dir = resolve_base_dir()
    target_path = locate_target(args.route, base_dir)
    pkl_path = find_pickle(target_path)

    img, meta = load_spectrogram(pkl_path, args.index, args.average)

    freq_res = meta.get('freq_resolution_hz')
    time_res = meta.get('time_resolution_ms')
    snr = meta.get('snr')

    plt.figure(figsize=(6.4, 5.4))
    im = plt.imshow(img, aspect='auto', origin='lower', cmap='magma')
    plt.colorbar(im, fraction=0.046, pad=0.04, label='dB')

    title_parts = [pkl_path.stem, meta['label']]
    if snr is not None:
        title_parts.append(f'SNR {snr} dB')
    plt.title(' | '.join(title_parts))

    xlabel = 'Time bins'
    if isinstance(time_res, (int, float)):
        xlabel += f' (~{time_res:.3f} ms hop)'
    ylabel = 'Frequency bins'
    if isinstance(freq_res, (int, float)):
        ylabel += f' (~{freq_res/1e3:.1f} kHz/bin)'
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.save, dpi=200)
    else:
        plt.show()


if __name__ == '__main__':
    main()
