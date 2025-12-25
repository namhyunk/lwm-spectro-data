# LWM-Spectro-Data: Wireless I/Q Baseband Spectrogram Dataset Generator

A complete, standalone pipeline for generating high-quality wireless communication datasets with proper MCS (Modulation and Coding Scheme) separation for foundation model training.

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

### 0) Clone + (Recommended) pull Git LFS data

Some cached channel/sample files are stored with Git LFS. If you cloned without LFS, the pipeline may fail with a “Git LFS pointer” error.

```bash
git clone https://github.com/namhyunk/ls_data
cd ls_data

# Only needed if this repo uses Git LFS in your clone
git lfs install
git lfs pull
```

### Prerequisites

The fastest path is to use the included one-shot installer.

```bash
./install.sh
conda activate lwm
```

If you prefer manual setup:

```bash
conda create -n lwm -c conda-forge python=3.11 pip -y
conda activate lwm
conda install -c conda-forge gnuradio -y
pip install -e .
```

Note: GNU Radio must be installed via conda (not PyPI).

### Basic Usage
```bash
# Generate multi-city wireless datasets
python -m core.receiver_pipeline

# Analyze TX signal separation (before channels)
python -m tests.analyze_tx_spectrograms

# Validate dataset separation quality
python -m tools.validate_separation
```

### DeepMIMO scenarios & API key (only if you need it)

This repo primarily consumes cached channel samples under `./deepmimo_cache/`. If you want to download raw DeepMIMO scenarios yourself, DeepMIMO v4 supports:

```python
import deepmimo as dm

# Download + store under ./deepmimo_scenarios/
dm.download('asu_campus_3p5')
```

DeepMIMO API keys are typically required for database operations like uploading a scenario (see DeepMIMO docs at https://deepmimo.net/). If your DeepMIMO setup prompts for a key during downloads, obtain it from deepmimo.net and follow their instructions.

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
