# LS Data: Wireless I/Q Baseband Spectrogram Dataset Generator

A complete, standalone pipeline for generating high-quality wireless communication datasets with proper MCS (Modulation and Coding Scheme) separation for foundation model training.

## ♻️ Reproducing the Dropbox `LWM-Spectro-Data` release (v1)

The LWM-Spectro dataset linked from the [`wi-lab/lwm-spectro`](https://huggingface.co/wi-lab/lwm-spectro) model card
was generated on 2025-09-23..10-09 by commit `67243db` of this repo. Branch `repro/dropbox-v1` regenerates it.
Full investigation: `docs/progress/261204_dropbox_v1_repro.md`.

**What the release contains**: 20 cities × 22 MCS (WiFi 8, LTE 7, 5G 7) × 7 SNR (−5…25 dB) × 3 mobility
(static / pedestrian 1.5 m/s / vehicular 30 m/s) = 9,240 files, each `{spectrograms: float32 (1000, 128, 128) dB,
configuration, statistics}` at
`<city>/<std>/<mod>/<rate>/SNR<x>dB/<mob>/win384_ovlp288/6160samples/512FFT/<timestamp>/spectrograms/spectrogram_6160samples_512FFT.pkl`
(~620 GiB).

**What "reproduce" means here**
- **L2 (statistical) for the released files** — verified on all 462 conditions of `city_0_newyork`: |Δmean| ≤ 0.15 dB,
  |z| < 3 for ≥ 97.6 %, the released LWM-Spectro MoE model routes/classifies regenerated and released data the same
  (Δ accuracy 0.06 %p); and on one city of each of the other three original generation processes
  (city_8, city_17, city_19 × 7 MCS × 21 conditions, 5 seeds): |z| < 3 for ≥ 96.6 %, |Δmean| ≤ 0.14 dB. Bit-exact (L3) reproduction of the *released* files is impossible: the original run seeded
  with Python's per-process salted `hash()` and created NeoRadium TDL channels without a seed (OS entropy).
- **L3 (bit-exact) for new runs** — the default `deterministic` seed policy makes reruns byte-identical for the same `--seed`.

**Hidden dependency now made explicit**: the release run reused a `channel_coding_cache/` written by code from before
2025-09-19 (it coded only the first `2048 × bits_per_symbol` PRBS bits; the cache key has no length). `--coding-mode v1`
(default) rebuilds/verifies exactly those entries (`core/v1_coding_cache.py`). Without them the TX signal differs, and
5G rate < 0.75 crashes (`apply_5g_coding` negative filler for ~3M-bit inputs).

```bash
# 1) environment (pins as of the release; keep caches off a small $HOME)
export CONDA_PKGS_DIRS=/scratch/$USER/conda-pkgs PIP_CACHE_DIR=/scratch/$USER/pip-cache
conda env create -p /scratch/$USER/envs/lwm-spectro-gen -f env/repro_dropbox_v1.yml   # lock: env/repro_dropbox_v1.lock.txt

# 2) real DeepMIMO channel cache (the repo's deepmimo_cache/ holds Git LFS pointers)
rclone copy <dropbox>:LWM-Spectro-Data/deepmimo_cache /scratch/$USER/deepmimo_cache   # sha256 == LFS oids of bee8f4a

# 3) generate (defaults = full release; subset with --cities/--standards/--mcs/--snr/--mobility)
python -m core.receiver_pipeline --deepmimo-cache /scratch/$USER/deepmimo_cache \
    --coding-cache /scratch/$USER/coding_cache_v1 --out /scratch/$USER/lwm_spectro_regen --workers 20 [--seed 0]
#   --legacy-random   original seeding (salted hash + unseeded TDL; not reproducible)
#   --timestamp T     fixed timestamp folder instead of now()

# 4) compare with the release (L1 + L2; >= 2 runs with different --seed enable z-scores)
python tools/compare_with_dropbox.py --dropbox-root <mirror> --gen-roots run_seed0 run_seed1 run_seed2 --cities city_0 --out cmp/

# tests
python -m pytest -q tests/test_repro_v1.py
```

Cost: ~60 s per 1000-sample file per core (≈ 155 CPU-hours for the full release). Each output folder also gets a
`manifest.json` (seed policy, coding-cache digest, DeepMIMO-cache sha256, git commit, package versions).

> The sections below describe the pipeline as originally written; some parameters there (e.g. `win64_ovlp16`,
> 32×32 outputs) predate the release. For the release the authoritative values are those in the pkl `configuration`:
> 30.72 MHz common rate, `nperseg=384`, `noverlap=288`, 512-point FFT, center 128 bins, `10*log10`.

## 🎯 Key Features

### ✅ **Standalone Operation**
- **No external dependencies**: Fully self-contained (no new_LWM required)
- **Cross-platform**: Works on any system with relative paths
- **1000 samples per file**: Compatible with new_LWM pretrain format

### ✅ **Realistic Signal Generation**
- **GNU Radio transmitters**: QPSK, QAM16, QAM64, QAM256
- **Sionna channel coding**: WiFi, LTE, 5G standards
- **Energy preservation**: No normalization (maintains MCS power characteristics)
- **DeepMIMO + Neoradium channels**: Realistic multipath and Doppler effects

### ✅ **High-Quality MCS Separation**
- **Random start points**: 1000 different signal extractions per MCS
- **Channel diversity**: 1000 different DeepMIMO positions per city
- **SNR range**: -5 to 25 dB (7 levels)
- **Mobility scenarios**: Static, pedestrian (1.5 m/s), vehicular (30 m/s)

## 🚀 Quick Start

### Prerequisites
```bash
conda activate lwm  # or your environment with TensorFlow, GNU Radio, Sionna
```

### Basic Usage
```bash
# Generate multi-city wireless datasets
python -m core.receiver_pipeline

# Analyze TX signal separation (before channels)
python -m tests.analyze_tx_spectrograms

# Validate dataset separation quality
python -m tools.validate_separation
```

## 🏗️ Architecture

### 📁 **Project Structure**
```
ls_data/
├── core/                           # Core pipeline modules
│   ├── receiver_pipeline.py        # 🚀 Main dataset generation pipeline
│   ├── signal_generator.py         # GNU Radio + Sionna signal generation
│   ├── transmitter.py              # GNU Radio transmitter integration
│   ├── dataset_generator.py        # Dataset generation logic (from new_LWM)
│   ├── sionna_channel_coding.py    # WiFi/LTE/5G channel coding
│   ├── deepmimo_neoradium_integration.py  # Realistic channel modeling
│   └── mcs_configs.py              # MCS configuration management
├── spectrograms/                   # 📊 Generated dataset output
│   └── city_*/standard/modulation/rate/SNR/mobility/...
├── deepmimo_cache/                 # 🏙️ Cached DeepMIMO channel data
├── channel_coding_cache/           # ⚡ Cached channel coding results
├── tests/                          # 🧪 Analysis and testing tools
└── tools/                          # 🔧 Validation utilities
```

### 📊 **Data Generation Flow**
```
1. Signal Generation:
   ├── PRBS data → Channel coding (cached)
   ├── GNU Radio transmitter → I/Q signals
   └── Random extraction → 1000 diverse signals

2. Channel Application:
   ├── DeepMIMO cache → 1000 different positions
   ├── Neoradium TDL → Realistic multipath + Doppler
   └── SNR levels → -5 to 25 dB

3. Spectrogram Generation:
   ├── STFT (win64_ovlp16) → Time-frequency analysis
   ├── 32x32 & 128x128 → Multiple resolutions
   └── 10*log10 scale → Optimal dynamic range
```

## 🎛️ **Configuration**

### 📡 **Supported Standards**
- **WiFi**: 2.4 GHz, BPSK/QPSK/QAM16/QAM64 (rates: 1/2, 3/4, 5/6)
- **LTE**: 2.5 GHz, QPSK/QAM16/QAM64 (rates: 1/3, 1/2, 2/3, 3/4)
- **5G**: 3.5 GHz, QPSK/QAM16/QAM64/QAM256 (rates: 1/3, 1/2, 3/4)

### 🏙️ **Available Cities** 
20 cities with cached DeepMIMO data:
- New York, Los Angeles, Chicago, Houston, Phoenix, Philadelphia
- Miami, San Diego, Dallas, San Jose, Austin, Jacksonville
- Fort Worth, Columbus, Charlotte, Seattle, Denver, Oklahoma City
- Santa Clara, Indianapolis

### ⚙️ **Generation Parameters**
```yaml
samples_per_file: 1000           # new_LWM pretrain format
vector_lengths: [1552, 6160]     # For 32x32 and 128x128 spectrograms
fft_sizes: [128, 512]            # Corresponding FFT sizes
snr_levels: [-5, 0, 5, 10, 15, 20, 25]  # dB
mobility: [static, pedestrian, vehicular]
energy_normalization: false     # Preserve MCS power differences
```

## 📈 **Quality Metrics**

### 🎯 **MCS Separation Performance**
- **Target separation ratio**: > 2.0
- **Current performance**: ~1.9-2.1 (Good quality)
- **Inter-cluster distance**: ~30-35
- **Intra-cluster variance**: ~15-18

### 📊 **Dataset Statistics**
- **Total scenarios**: 1-20 cities (configurable)
- **Standards per city**: WiFi, LTE, 5G
- **MCS configurations**: 7-8 per standard
- **Conditions per MCS**: 7 SNR × 3 mobility = 21 conditions
- **Samples per condition**: 1000 spectrograms
- **File size**: ~12-125 MB per file

## 🔧 **Advanced Usage**

### 🎛️ **Customize Generation**
Edit `core/receiver_pipeline.py`:
```python
# Change scenarios
scenarios = ["city_1_losangeles", "city_2_chicago"]  # Add more cities

# Change standards  
standards = ["LTE", "5G"]  # Remove WiFi if not needed

# Change SNR range
snr_levels = [10, 15, 20]  # Focus on high SNR
```

### 📊 **Analysis Tools**
```bash
# TX signal analysis (before channels)
python -m tests.analyze_tx_spectrograms

# Separation validation
python -m tools.validate_separation

# Custom analysis
from core import SignalGenerator, ChannelProcessor
```

## 🔬 **Technical Details**

### 🎯 **Signal Generation**
- **PRBS source**: ITU-T PRBS-15 (100KB cached)
- **Channel coding**: Sionna Turbo/LDPC (cached per MCS)
- **GNU Radio**: Proper symbol mapping with RRC filtering
- **Diversity**: Random start points for each signal

### 📡 **Channel Modeling**
- **DeepMIMO**: Ray-tracing based realistic channels
- **Neoradium TDL**: Advanced time-domain channel modeling
- **Frequency mapping**: Standard-specific carrier frequencies
- **Mobility**: Realistic Doppler profiles

### 📊 **Spectrogram Engine**
- **STFT parameters**: win64_ovlp16 (nperseg=64, noverlap=16)
- **Frequency extraction**: Center 32/128 bins
- **Power scale**: 10*log10 (better than 20*log10)
- **Target sizes**: 32×32 and 128×128

## 🚨 **Troubleshooting**

### Common Issues
1. **Import errors**: Ensure `conda activate lwm` is active
2. **Missing cache**: DeepMIMO cache files must be present
3. **Memory issues**: Reduce number of cities if needed
4. **Disk space**: Each city generates ~1-5 GB of data

### Performance Tips
- **Use SSD**: Faster I/O for large dataset generation
- **Monitor memory**: 1000 samples × multiple conditions can use significant RAM
- **Cache utilization**: Channel coding cache speeds up generation significantly

## 📄 License

See LICENSE file for details.

## 🤝 Contributing

This is a standalone, optimized version of wireless dataset generation pipeline. 
For issues or improvements, please create an issue or pull request.

---
**Note**: This project is completely independent and does not require new_LWM or any external repositories.
