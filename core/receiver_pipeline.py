#!/usr/bin/env python3
"""
Enhanced Multi-City Wireless Dataset Generator
Complete implementation of new_LWM main_datagen.py --pretrain approach
No fallback mechanisms - fail fast on errors
"""

import numpy as np
import logging
import os
import sys
import pickle
import random
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from fractions import Fraction

from scipy.signal import resample_poly

from .paths import get_spectrogram_base_dir, get_deepmimo_cache_dir, get_coding_cache_dir

# Set up logging
logger = logging.getLogger(__name__)

SPECTROGRAM_BASE_DIR = str(get_spectrogram_base_dir())

# The DeepMIMO cache pickles reference the top-level module `deepmimo_neoradium_integration`
# (ChannelSample); the original code appended './core' (cwd-relative). Use this file's directory instead.
_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CORE_DIR not in sys.path:
    sys.path.append(_CORE_DIR)

@dataclass
class DopplerProfile:
    """Doppler profile configuration"""
    name: str
    max_speed_mps: float
    description: str


@dataclass
class SpectrogramConfig:
    """Spectrogram generation parameters per wireless standard"""
    sample_rate: float
    nperseg: int
    noverlap: int


class ChannelProcessor:
    """Enhanced channel processor with DeepMIMO cache and Neoradium TDL"""
    
    def __init__(self, cache_dir: str | None = None):
        cache_dir = str(cache_dir) if cache_dir is not None else str(get_deepmimo_cache_dir())
        self.cache_dir = cache_dir
        self.doppler_profiles = {
            'static': DopplerProfile('static', 0.0, 'Static user'),
            'pedestrian': DopplerProfile('pedestrian', 1.5, 'Pedestrian (1.5 m/s)'),
            'vehicular': DopplerProfile('vehicular', 30.0, 'Vehicular (30 m/s)')
        }
        
        # Standard-specific frequency mapping
        self.frequency_mapping = {
            'WiFi': 2.4e9,  # 2.4 GHz
            'LTE': 2.5e9,   # 2.5 GHz  
            '5G': 3.5e9     # 3.5 GHz
        }
        self.channel_cache = {}
        self.original_sample_rates = {
            'WiFi': 20e6,
            'LTE': 30.72e6,
            '5G': 61.44e6
        }
        self.common_sample_rate = 30.72e6
        self.common_spectrogram_config = SpectrogramConfig(
            sample_rate=self.common_sample_rate,
            nperseg=384,
            noverlap=288
        )
        self.spectrogram_configs = {
            'WiFi': self.common_spectrogram_config,
            'LTE': self.common_spectrogram_config,
            '5G': self.common_spectrogram_config,
            'default': self.common_spectrogram_config
        }
        # Thermal noise floor estimation: N = kT (≈ -174 dBm/Hz) × bandwidth.
        thermal_noise_density_w = 10 ** ((-174.0 - 30.0) / 10.0)  # Convert dBm/Hz to W/Hz
        # Effective baseband bandwidth equals quarter of the sample rate (we keep FFT/4 bins).
        self.effective_bandwidth_hz = self.common_sample_rate / 4.0
        self.target_noise_power: float = thermal_noise_density_w * self.effective_bandwidth_hz

        logger.info("🔄 Enhanced Channel Processor initialized")
        logger.info(f"   Cache directory: {cache_dir}")
    
    def load_channel_samples(self, city_name: str) -> List[Any]:
        """Load channel samples for specific city"""
        
        if city_name in self.channel_cache:
            return self.channel_cache[city_name]
        
        cache_file = os.path.join(self.cache_dir, f"{city_name}_3p5_samples.pkl")
        
        if not os.path.exists(cache_file):
                raise FileNotFoundError(f"Channel data not found for city: {city_name}")
        
        logger.info(f"📂 Loading channel data: {os.path.basename(cache_file)}")
        
        with open(cache_file, 'rb') as f:
            samples = pickle.load(f)
        
        self.channel_cache[city_name] = samples
        logger.info(f"   ✅ Loaded {len(samples)} channel samples")
        
        return samples
    
    def apply_neoradium_channel_with_cache(
        self,
        tx_signal: np.ndarray,
        channel_sample: Any,
        standard: str,
        doppler_profile: str,
        snr_db: float,
        scenario_name: str | None = None,
        noise_seed: int | None = None,
        add_awgn_noise: bool = True,
        tdl_seed: int | None = None,
    ) -> np.ndarray:
        """Apply Neoradium TDL channel using DeepMIMO cache data (no fallback).

        ``tdl_seed`` seeds the NeoRadium TdlChannel (fading phases). ``None`` = NeoRadium's global RNG,
        which is how the Dropbox v1 data was generated (not reproducible).
        """

        # Use ls_data's own neoradium integration
        from .deepmimo_neoradium_integration import ChannelGenerator, apply_neoradium_correctly
        
        # Standard-specific frequency
        frequency_hz = self.frequency_mapping.get(standard, 3.5e9)
        
        # Doppler speed
        profile = self.doppler_profiles.get(doppler_profile, self.doppler_profiles['static'])
        speed_mps = profile.max_speed_mps
        
        # Create TDL channel using DeepMIMO cache sample
        channel_gen = ChannelGenerator()
        sample_index = getattr(channel_sample, 'index', 0)
        
        effective_scenario = scenario_name
        if effective_scenario is None:
            effective_scenario = getattr(channel_sample, 'scenario', None)
        if effective_scenario is None:
            raise ValueError('Scenario name is required to apply NeoRadium channels')

        tdl_channel, channel_info = channel_gen.get_enhanced_channel(
            standard=standard,
            frequency_hz=frequency_hz,
            sample_index=sample_index,
            scenario_name=effective_scenario,
            speed_mps=speed_mps,
            deterministic_seed=tdl_seed,
        )
        
        # Apply TDL channel (no fallback)
        if tdl_channel is None:
            raise RuntimeError(f"Neoradium TDL channel creation failed for {standard} {doppler_profile}")
        
        # Set noise seed for consistent noise generation
        if noise_seed is not None:
            np.random.seed(noise_seed)
        
        rx_signal = apply_neoradium_correctly(tdl_channel, tx_signal, snr_db)

        if add_awgn_noise and snr_db is not None and not np.isinf(snr_db):
            target_noise_power = getattr(self, 'target_noise_power', None)
            return self._apply_snr(rx_signal, snr_db, noise_seed, target_noise_power)

        return np.asarray(rx_signal, dtype=np.complex64)

    @staticmethod
    def _apply_snr(signal: np.ndarray, snr_db: float, noise_seed: int | None = None,
                   target_noise_power: float | None = None) -> np.ndarray:
        """Adjust signal amplitude (or noise) so that SNR matches the desired value.

        Default behaviour keeps noise fixed at the provided power (or 1.0 if None)
        and scales the signal. If `target_noise_power` is None, the function falls back
        to the legacy behaviour of adjusting noise variance.
        """

        if snr_db is None or np.isinf(snr_db):
            return signal

        if target_noise_power is not None:
            signal_power = np.mean(np.abs(signal) ** 2)
            if signal_power <= 0:
                return signal

            desired_signal_power = target_noise_power * (10 ** (snr_db / 10.0))
            if desired_signal_power <= 0:
                return signal

            scaled_signal = signal * np.sqrt(desired_signal_power / signal_power)

            rng = np.random.default_rng(noise_seed)
            noise_sigma = np.sqrt(target_noise_power / 2.0)
            noise = (rng.normal(0.0, noise_sigma, scaled_signal.shape)
                     + 1j * rng.normal(0.0, noise_sigma, scaled_signal.shape))
            return (scaled_signal + noise).astype(signal.dtype, copy=False)

        # Legacy path: adjust noise variance to reach target SNR
        rng = np.random.default_rng(noise_seed)
        signal_power = np.mean(np.abs(signal) ** 2)
        if signal_power <= 0:
            return signal

        noise_power = signal_power / (10 ** (snr_db / 10.0))
        noise_sigma = np.sqrt(noise_power / 2.0)
        noise = (rng.normal(0.0, noise_sigma, signal.shape)
                 + 1j * rng.normal(0.0, noise_sigma, signal.shape))
        return (signal + noise).astype(signal.dtype, copy=False)
    
    def _generate_spectrogram(self, signal: np.ndarray, fft_size: int,
                            standard: str, target_size: int = 128,
                            apply_enhancement: bool = True) -> np.ndarray:
        """Generate spectrogram (32x32 or 128x128)"""

        config = self.spectrogram_configs.get(standard, self.spectrogram_configs['default'])
        nperseg = config.nperseg
        noverlap = config.noverlap
        hop_length = max(nperseg - noverlap, 1)

        # Resample to the common sample rate if needed
        signal = self._resample_to_common(signal, standard)

        if fft_size < nperseg:
            fft_size = nperseg
        
        # Calculate required signal length for target size
        target_time_frames = target_size
        required_signal_length = (target_time_frames - 1) * hop_length + nperseg
        
        # Adjust signal length
        if len(signal) < required_signal_length:
            repeat_factor = (required_signal_length // len(signal)) + 1
            signal = np.tile(signal, repeat_factor)[:required_signal_length]
        else:
            signal = signal[:required_signal_length]
        
        # STFT computation
        num_frames = target_time_frames
        spectrogram = np.zeros((fft_size, num_frames))
        
        for i in range(num_frames):
            start_idx = i * hop_length
            frame = signal[start_idx:start_idx + nperseg]
            
            if len(frame) < nperseg:
                frame = np.pad(frame, (0, nperseg - len(frame)))
            
            # Apply Hanning window
            windowed = frame * np.hanning(nperseg)
            
            # Zero-padding to fft_size
            if len(windowed) < fft_size:
                windowed = np.pad(windowed, (0, fft_size - len(windowed)))
            
            # FFT (full spectrum) and shift DC to center
            fft_result = np.fft.fft(windowed, n=fft_size)
            power_spectrum = np.abs(np.fft.fftshift(fft_result))**2
            spectrogram[:, i] = power_spectrum
        
        # Extract center frequency bins (target_size × target_size)
        freq_bins = spectrogram.shape[0]
        if freq_bins < target_size:
            pad_amount = target_size - freq_bins
            pad_top = pad_amount // 2
            pad_bottom = pad_amount - pad_top
            spectrogram = np.pad(spectrogram, ((pad_top, pad_bottom), (0, 0)), mode='constant', constant_values=0.0)
            freq_bins = spectrogram.shape[0]

        center_start = max(freq_bins // 2 - target_size // 2, 0)
        center_end = center_start + target_size
        spectrogram_cropped = spectrogram[center_start:center_end, :]
        
        # dB conversion
        spectrogram_db = 10 * np.log10(spectrogram_cropped + 1e-12)

        # Apply combined enhancement for improved MCS separation
        if apply_enhancement:
            spectrogram_db = self._apply_combined_enhancement(spectrogram_db)

        return spectrogram_db

    def _resample_to_common(self, signal: np.ndarray, standard: str) -> np.ndarray:
        target_sr = self.common_spectrogram_config.sample_rate
        orig_sr = self.original_sample_rates.get(standard, target_sr)
        if np.isclose(orig_sr, target_sr):
            return signal

        ratio = Fraction.from_float(float(target_sr) / float(orig_sr)).limit_denominator(1000)
        if ratio.numerator == ratio.denominator:
            return signal

        resampled = resample_poly(signal, ratio.numerator, ratio.denominator)
        return resampled.astype(np.complex64, copy=False)

    def _apply_combined_enhancement(self, spectrogram: np.ndarray) -> np.ndarray:
        """Apply combined signal enhancement for improved MCS separation"""
        from scipy.signal import wiener
        from scipy.ndimage import gaussian_filter

        # Step 1: Wiener filtering (noise reduction)
        filtered = wiener(spectrogram, mysize=3)

        # Step 2: Gaussian smoothing (reduce high-frequency noise)
        smoothed = gaussian_filter(filtered, sigma=0.5)

        # Step 3: Contrast enhancement (amplify MCS differences)
        enhanced = (smoothed - np.min(smoothed)) / (np.max(smoothed) - np.min(smoothed) + 1e-8)

        # Step 4: Adaptive thresholding (remove low-power noise)
        threshold = np.percentile(enhanced, 10)
        enhanced[enhanced < threshold] = 0

        return enhanced
    
# ----------------------------------------------------------------------------------------------------------
# Dropbox `LWM-Spectro-Data` (v1) generation
#
# The per-sample computation below is unchanged from commit 67243db (the code that generated the Dropbox
# release on 2025-09-23). Changes on branch repro/dropbox-v1 (docs/progress/261204_dropbox_v1_repro.md):
#   * configuration (cities / standards / MCS / SNR / mobility / sample count / paths) is a parameter, not
#     hard-coded; default = the full release (20 cities x 22 MCS x 7 SNR x 3 mobility x 1000 samples);
#   * seeds go through core.seeding.SeedPolicy: "deterministic" (default, byte-identical reruns) or "legacy"
#     (salted hash() + unseeded NeoRadium TDL, exactly like the original run);
#   * coding_mode "v1" rebuilds/verifies the pre-09-19 channel-coding cache the release silently depended on;
#   * work is split into (city, standard, MCS) units that can run in parallel processes;
#   * integrity gates (shape, finiteness) and a manifest.json next to each pkl.
# ----------------------------------------------------------------------------------------------------------

ALL_CITIES = [
    "city_0_newyork", "city_1_losangeles", "city_2_chicago", "city_3_houston", "city_4_phoenix",
    "city_5_philadelphia", "city_6_miami", "city_7_sandiego", "city_8_dallas", "city_9_sanfrancisco",
    "city_10_austin", "city_11_santaclara", "city_12_fortworth", "city_13_columbus", "city_14_charlotte",
    "city_15_indianapolis", "city_16_sanfrancisco", "city_17_seattle", "city_18_denver", "city_19_oklahoma",
]
STANDARDS = ["WiFi", "LTE", "5G"]
SNR_LEVELS = [-5, 0, 5, 10, 15, 20, 25]
SPEED_SCENARIOS = {'static': 0, 'pedestrian': 1.5, 'vehicular': 30}
VEC_LENGTH = 6160      # I/Q samples per spectrogram (native rate)
FFT_SIZE = 512
TARGET_SIZE = 128
NUM_SAMPLES = 1000     # spectrograms per file
MARGIN_LENGTH = 2000   # TDL stabilisation margin (discarded)
APPLY_SPECTROGRAM_ENHANCEMENT = False  # released data: plain 10*log10 power, no enhancement


def rate_folder(code_rate: float) -> str:
    """Folder token for a code rate (e.g. 0.5 -> 'rate1-2'), as in the original pipeline."""
    if code_rate == 1/3:
        return "rate1-3"
    if code_rate == 1/2:
        return "rate1-2"
    if code_rate == 2/3:
        return "rate2-3"
    if code_rate == 3/4:
        return "rate3-4"
    if code_rate == 5/6:
        return "rate5-6"
    return f"rate{code_rate:.3f}".replace(".", "-")


def mcs_internal_name(mcs: str) -> str:
    """'QPSK_1/2' -> 'QPSK_500' (MCSConfig.mcs_name); internal names pass through unchanged."""
    if "/" not in mcs:
        return mcs
    mod, rate = mcs.split("_", 1)
    num, den = rate.split("/")
    rate_str = f"{int(num) / int(den):.3f}".replace("0.", "").replace(".", "_")
    if rate_str.endswith("_"):
        rate_str = rate_str[:-1]
    return f"{mod}_{rate_str}"


def resolve_cities(names: Optional[List[str]]) -> List[str]:
    """Accept full names ('city_0_newyork'), prefixes ('city_0') or 'all'."""
    if not names or names == ["all"]:
        return list(ALL_CITIES)
    out = []
    for n in names:
        hits = [c for c in ALL_CITIES if c == n or c.startswith(n.rstrip("_") + "_")]
        if len(hits) != 1:
            raise ValueError(f"city {n!r} matches {hits or 'nothing'}; known: {ALL_CITIES}")
        out.append(hits[0])
    return out


@dataclass
class GenerationConfig:
    """What to generate and where. Defaults reproduce the full Dropbox v1 release."""
    scenarios: List[str] = None
    standards: List[str] = None
    mcs: Optional[List[str]] = None          # e.g. ["QPSK_1/2"] or ["QPSK_500"]; None = all MCS of each standard
    snr_levels: List[int] = None
    mobilities: List[str] = None
    num_samples: int = NUM_SAMPLES
    output_dir: str = None
    deepmimo_cache_dir: str = None
    coding_cache_dir: str = None
    coding_mode: str = "v1"                  # "v1" (Dropbox release) | "as-is" (whatever cache exists)
    seed_mode: str = "deterministic"         # "deterministic" | "legacy"
    base_seed: int = 0
    timestamp: Optional[str] = None          # None -> datetime.now() per file (original behaviour)
    write_manifest: bool = True

    def __post_init__(self) -> None:
        self.scenarios = resolve_cities(self.scenarios)
        self.standards = list(self.standards or STANDARDS)
        self.snr_levels = list(SNR_LEVELS if self.snr_levels is None else self.snr_levels)
        self.mobilities = list(self.mobilities or SPEED_SCENARIOS.keys())
        self.output_dir = str(self.output_dir or SPECTROGRAM_BASE_DIR)
        self.deepmimo_cache_dir = str(self.deepmimo_cache_dir or get_deepmimo_cache_dir())
        self.coding_cache_dir = str(self.coding_cache_dir or get_coding_cache_dir())
        bad = [s for s in self.standards if s not in STANDARDS] + [m for m in self.mobilities if m not in SPEED_SCENARIOS]
        if bad:
            raise ValueError(f"unknown standard/mobility: {bad}")
        if self.coding_mode not in ("v1", "as-is"):
            raise ValueError(f"coding_mode must be 'v1' or 'as-is', got {self.coding_mode!r}")


def _export_paths(cfg: GenerationConfig) -> None:
    """Point the modules that read paths from the environment at this run's directories."""
    os.environ["LS_DEEPMIMO_CACHE_DIR"] = cfg.deepmimo_cache_dir
    os.environ["LS_CODING_CACHE_DIR"] = cfg.coding_cache_dir
    os.environ["DEEPMIMO_CACHE_ONLY"] = "1"


def load_city_channel_samples(deepmimo_cache_dir: str, scenario: str) -> List[Any]:
    """Load ``<scenario>_3p5_samples.pkl`` (fails loudly on a Git LFS pointer)."""
    cache_file = os.path.join(deepmimo_cache_dir, f"{scenario}_3p5_samples.pkl")
    if not os.path.exists(cache_file):
        raise FileNotFoundError(f"Channel data not found for city {scenario}: {cache_file}")
    with open(cache_file, 'rb') as f:
        head = f.read(64)
    if head.startswith(b"version https://git-lfs.github.com"):
        raise FileNotFoundError(
            f"{cache_file} is a Git LFS pointer. Use the real cache from Dropbox "
            f"(LWM-Spectro-Data/deepmimo_cache) and pass --deepmimo-cache / LS_DEEPMIMO_CACHE_DIR.")
    with open(cache_file, 'rb') as f:
        return pickle.load(f)


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _provenance() -> Dict[str, Any]:
    """Code version and package versions for manifest.json."""
    import subprocess
    import importlib.metadata as md
    repo = os.path.dirname(_CORE_DIR)
    try:
        commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "core"],
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        commit, dirty = "unknown", None
    pkgs = {}
    for p in ("numpy", "scipy", "sionna", "tensorflow", "neoradium", "deepmimo", "scikit-commpy"):
        try:
            pkgs[p] = md.version(p)
        except Exception:
            pkgs[p] = None
    try:
        from gnuradio import gr
        pkgs["gnuradio"] = gr.version()
    except Exception:
        pkgs["gnuradio"] = None
    return {"git_commit": commit, "core_dirty": dirty, "packages": pkgs}


def generate_unit(cfg: GenerationConfig, scenario_name: str, assigned_standard: str, mcs_name: str) -> List[str]:
    """Generate all (SNR x mobility) files of one (city, standard, MCS). Returns written pkl paths.

    Runs in its own process when parallelised; everything it needs comes from ``cfg``.
    """
    import json
    from datetime import datetime
    from .seeding import SeedPolicy, seed_neoradium_global
    from .signal_generator import SignalGenerator
    from .mcs_configs import MCSManager
    from .v1_coding_cache import v1_cache_filename, load_entry, entry_digest

    _export_paths(cfg)
    policy = SeedPolicy(cfg.seed_mode, cfg.base_seed)
    seed_neoradium_global(policy)

    vec_length, fft_size = VEC_LENGTH, FFT_SIZE
    channel_samples = load_city_channel_samples(cfg.deepmimo_cache_dir, scenario_name)
    logger.info(f"🏙️ {scenario_name} {assigned_standard} {mcs_name}: {len(channel_samples)} cached channel samples")

    configs = {c.mcs_name: c for c in MCSManager().get_mcs_configs(assigned_standard)}
    if mcs_name not in configs:
        raise ValueError(f"{mcs_name} is not an MCS of {assigned_standard}: {list(configs)}")
    config = configs[mcs_name]

    signal_gen = SignalGenerator()
    signal_gen.set_standard(assigned_standard)
    signal_gen.seed_policy = policy
    signals, labels = signal_gen.generate_mcs_signals(
        mcs_name=config.mcs_name,
        num_signals=cfg.num_samples,
        vec_length=vec_length,
        standard=assigned_standard
    )
    if not signals:
        raise RuntimeError(f"Dataset generation failed: no signals for {scenario_name}-{assigned_standard}-{mcs_name}")

    provenance = _provenance() if cfg.write_manifest else None
    coding_file = os.path.join(cfg.coding_cache_dir, v1_cache_filename(assigned_standard, config.modulation, config.code_rate))
    coding_digest = entry_digest(*load_entry(coding_file)) if (cfg.write_manifest and os.path.exists(coding_file)) else None
    deepmimo_sha = _sha256_file(os.path.join(cfg.deepmimo_cache_dir, f"{scenario_name}_3p5_samples.pkl")) if cfg.write_manifest else None

    channel_processor = ChannelProcessor(cache_dir=cfg.deepmimo_cache_dir)
    written: List[str] = []

    # Process each SNR and doppler combination (same loop order as the original run)
    for snr_db in cfg.snr_levels:
        for doppler_profile in cfg.mobilities:
            spectrograms = []
            num_samples = len(signals)

            # Channel selection depends on the scenario only (as in the original run)
            random.seed(policy.channel_selection(scenario_name))
            selected_channels = random.sample(channel_samples, min(num_samples, len(channel_samples)))

            for sample_idx in range(num_samples):
                try:
                    # Select TX signal and channel
                    tx_signal = signals[sample_idx % len(signals)]
                    channel_sample = selected_channels[sample_idx % len(selected_channels)]

                    # Apply TDL channel stabilization margin
                    margin_length = MARGIN_LENGTH
                    total_needed = vec_length + margin_length

                    if len(tx_signal) >= total_needed:
                        signal_with_margin = tx_signal[:total_needed]
                    else:
                        signal_with_margin = np.tile(tx_signal, (total_needed // len(tx_signal)) + 1)[:total_needed]

                    # Apply Neoradium TDL channel with consistent noise seed
                    noise_seed = policy.noise(scenario_name, assigned_standard, config.mcs_name, sample_idx)
                    tdl_seed = policy.tdl(scenario_name, assigned_standard, config.mcs_name, snr_db, doppler_profile, sample_idx)
                    rx_signal_with_margin = channel_processor.apply_neoradium_channel_with_cache(
                        signal_with_margin,
                        channel_sample,
                        assigned_standard,
                        doppler_profile,
                        snr_db,
                        scenario_name=scenario_name,
                        noise_seed=noise_seed,
                        tdl_seed=tdl_seed,
                    )

                    # Remove margin and use stabilized signal
                    if len(rx_signal_with_margin) >= total_needed:
                        rx_signal = rx_signal_with_margin[margin_length:margin_length + vec_length]
                    else:
                        rx_signal = rx_signal_with_margin[-vec_length:]

                    # Generate spectrogram (always 128x128)
                    spectrogram = channel_processor._generate_spectrogram(
                        rx_signal,
                        fft_size,
                        assigned_standard,
                        target_size=TARGET_SIZE,
                        apply_enhancement=APPLY_SPECTROGRAM_ENHANCEMENT
                    )

                    spectrograms.append(spectrogram)

                    if (sample_idx + 1) % 100 == 0:
                        logger.info(f"            📈 {config.mcs_name} {snr_db}dB {doppler_profile}: {sample_idx + 1}/{num_samples}")

                except Exception as e:
                    logger.error(f"Error processing sample {sample_idx}: {e}")
                    raise RuntimeError(f"Channel processing failed: {e}")

            # Save individual file per config
            timestamp = cfg.timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            rate_str = rate_folder(config.code_rate)

            spectrogram_config = channel_processor.spectrogram_configs.get(
                assigned_standard,
                channel_processor.spectrogram_configs['default']
            )
            window_label = f"win{spectrogram_config.nperseg}_ovlp{spectrogram_config.noverlap}"

            folder_path = os.path.join(
                cfg.output_dir,
                scenario_name,
                assigned_standard,
                config.modulation,
                rate_str,
                f"SNR{snr_db}dB",
                doppler_profile,
                window_label,
                f"{vec_length}samples",
                f"{fft_size}FFT",
                timestamp,
                "spectrograms"
            )

            os.makedirs(folder_path, exist_ok=True)

            spectrogram_array = np.array(spectrograms, dtype=np.float32)
            # Integrity gates (shape / NaN-Inf): fail loudly, never write a bad file
            expected_shape = (num_samples, TARGET_SIZE, TARGET_SIZE)
            if spectrogram_array.shape != expected_shape:
                raise RuntimeError(f"shape gate: {spectrogram_array.shape} != {expected_shape}")
            if not np.isfinite(spectrogram_array).all():
                raise RuntimeError(f"NaN/Inf gate: NaN={np.isnan(spectrogram_array).sum()} Inf={np.isinf(spectrogram_array).sum()}")
            # Derive final spectrogram dimensions directly from the array
            freq_bins = int(spectrogram_array.shape[1]) if spectrogram_array.ndim >= 2 else 0
            time_bins = int(spectrogram_array.shape[2]) if spectrogram_array.ndim >= 3 else freq_bins
            stats = {
                'mean': float(np.mean(spectrogram_array)),
                'std': float(np.std(spectrogram_array)),
                'min': float(np.min(spectrogram_array)),
                'max': float(np.max(spectrogram_array))
            }

            file_data = {
                'spectrograms': spectrogram_array,
                'configuration': {
                    'standard': assigned_standard,
                    'modulation': config.modulation,
                    'code_rate': config.code_rate,
                    'channel_coding': f'{assigned_standard} Channel Coding',
                    'snr': snr_db,
                    'speed': doppler_profile,
                    'signal_length': vec_length,
                    'fft_size': fft_size,
                    'nperseg': spectrogram_config.nperseg,
                    'noverlap': spectrogram_config.noverlap,
                    'sample_rate': spectrogram_config.sample_rate,
                    'freq_resolution_hz': spectrogram_config.sample_rate / fft_size,
                    'time_resolution_ms': (spectrogram_config.nperseg - spectrogram_config.noverlap) / spectrogram_config.sample_rate * 1000,
                    'freq_bins': freq_bins,
                    'time_bins': time_bins
                },
                'statistics': stats
            }

            file_path = os.path.join(folder_path, f"spectrogram_{vec_length}samples_{fft_size}FFT.pkl")
            with open(file_path, 'wb') as f:
                pickle.dump(file_data, f)
            written.append(file_path)

            if cfg.write_manifest:
                manifest = {
                    "dataset": "LWM-Spectro-Data v1 regeneration (lwm-spectro-data, branch repro/dropbox-v1)",
                    "condition": {"scenario": scenario_name, "standard": assigned_standard, "mcs_name": config.mcs_name,
                                  "modulation": config.modulation, "code_rate": config.code_rate, "snr_db": snr_db,
                                  "mobility": doppler_profile, "num_samples": num_samples},
                    "seed_policy": policy.describe(),
                    "coding_mode": cfg.coding_mode,
                    "coding_cache_entry": {"file": os.path.basename(coding_file), "digest": coding_digest},
                    "deepmimo_cache_sha256": deepmimo_sha,
                    "spectrograms_sha256": __import__("hashlib").sha256(spectrogram_array.tobytes()).hexdigest(),
                    "provenance": provenance,
                    "created": datetime.now().isoformat(timespec="seconds"),
                }
                with open(os.path.join(folder_path, "manifest.json"), "w") as mf:
                    json.dump(manifest, mf, indent=2)

            file_size = os.path.getsize(file_path) / (1024*1024)
            logger.info(f"            💾 {config.mcs_name} {snr_db}dB {doppler_profile}: {file_size:.1f}MB, {len(spectrograms)} spectrograms")

            # Append summary to global SNR log for later normalization use
            log_entry = (
                f"{scenario_name},{assigned_standard},{config.mcs_name},{rate_str},"
                f"{snr_db},{doppler_profile},{len(spectrograms)},"
                f"{stats['mean']:.6f},{stats['std']:.6f},{stats['min']:.6f},{stats['max']:.6f},"
                f"{spectrogram_config.sample_rate:.2f},{spectrogram_config.nperseg},{spectrogram_config.noverlap}\n"
            )
            log_dir = os.path.join(cfg.output_dir, "logs")
            os.makedirs(log_dir, exist_ok=True)
            append_snr_log(os.path.join(log_dir, "snr_statistics.csv"), log_entry)

    return written


SNR_LOG_HEADER = ("scenario,standard,mcs,code_rate,snr_db,doppler,num_samples,mean,std,min,max,"
                  "sample_rate_hz,nperseg,noverlap\n")


def append_snr_log(log_path: str, entry: str) -> None:
    """Append one row to the shared snr_statistics.csv; safe when several worker processes write at once.

    The header is written once, by whichever writer finds the file empty while holding an exclusive lock.
    """
    import fcntl
    with open(log_path, "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX)
        except OSError:  # file system without flock support: fall back to unlocked append
            pass
        if os.fstat(fh.fileno()).st_size == 0:
            fh.write(SNR_LOG_HEADER)
        fh.write(entry)
        fh.flush()


def plan_units(cfg: GenerationConfig) -> List[Tuple[str, str, str]]:
    """(scenario, standard, mcs_name) units in the original loop order."""
    from .mcs_configs import MCSManager

    wanted = None if not cfg.mcs else {mcs_internal_name(m) for m in cfg.mcs}
    manager = MCSManager()
    units = []
    for scenario in cfg.scenarios:
        for standard in cfg.standards:
            for c in manager.get_mcs_configs(standard):
                if wanted is None or c.mcs_name in wanted:
                    units.append((scenario, standard, c.mcs_name))
    if wanted is not None:
        missing = wanted - {u[2] for u in units}
        if missing:
            raise ValueError(f"MCS not found in the selected standards: {sorted(missing)}")
    return units


def create_multi_city_dataset(cfg: GenerationConfig | None = None, workers: int = 1) -> Dict[Tuple[str, str, str], List[str]]:
    """Generate the configured part of the dataset. Default ``cfg`` = full Dropbox v1 release."""
    from .seeding import SeedPolicy
    from .signal_generator import default_prbs_path

    cfg = cfg or GenerationConfig()
    _export_paths(cfg)
    units = plan_units(cfg)
    logger.info("🚀 LWM-Spectro-Data v1 generation: %d cities x %s -> %d units, %d SNR x %d mobility, %d samples/file",
                len(cfg.scenarios), cfg.standards, len(units), len(cfg.snr_levels), len(cfg.mobilities), cfg.num_samples)
    logger.info("   seed=%s(base %d) coding=%s out=%s", cfg.seed_mode, cfg.base_seed, cfg.coding_mode, cfg.output_dir)

    if cfg.coding_mode == "v1":
        from .v1_coding_cache import ensure_v1_coding_cache
        prbs_path = default_prbs_path()
        ensure_v1_coding_cache(cfg.coding_cache_dir, prbs_path, SeedPolicy(cfg.seed_mode, cfg.base_seed), cfg.standards)

    results: Dict[Tuple[str, str, str], List[str]] = {}
    if workers <= 1:
        for unit in units:
            results[unit] = generate_unit(cfg, *unit)
        return results

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    for var in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ.setdefault(var, "1")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futures = {ex.submit(generate_unit, cfg, *unit): unit for unit in units}
        try:
            for fut in as_completed(futures):
                unit = futures[fut]
                results[unit] = fut.result()  # re-raises a worker failure
                logger.info("✅ unit done %s (%d/%d)", unit, len(results), len(units))
        except BaseException:
            # fail fast: drop every unit not yet started (running units finish), then re-raise
            n_cancelled = sum(f.cancel() for f in futures)
            logger.error("❌ unit failed; cancelled %d pending units", n_cancelled)
            ex.shutdown(wait=True, cancel_futures=True)
            raise
    return results


def build_arg_parser():
    import argparse
    p = argparse.ArgumentParser(
        prog="python -m core.receiver_pipeline",
        description="Regenerate the Dropbox LWM-Spectro-Data (v1) spectrograms. Defaults = full release.")
    p.add_argument("--cities", nargs="+", default=["all"], help="city names or prefixes (city_0 ...), or 'all'")
    p.add_argument("--standards", nargs="+", default=STANDARDS, choices=STANDARDS)
    p.add_argument("--mcs", nargs="+", default=None, help="e.g. QPSK_1/2 QAM16_3/4 (default: all MCS)")
    p.add_argument("--snr", nargs="+", type=int, default=SNR_LEVELS)
    p.add_argument("--mobility", nargs="+", default=list(SPEED_SCENARIOS), choices=list(SPEED_SCENARIOS))
    p.add_argument("--num-samples", type=int, default=NUM_SAMPLES, help="spectrograms per file (release: 1000)")
    p.add_argument("--out", default=None, help="output root (default: LS_SPECTROGRAM_DIR or ./spectrograms)")
    p.add_argument("--deepmimo-cache", default=None, help="dir with <city>_3p5_samples.pkl (default: LS_DEEPMIMO_CACHE_DIR or ./deepmimo_cache)")
    p.add_argument("--coding-cache", default=None, help="channel-coding cache dir (default: LS_CODING_CACHE_DIR or ./channel_coding_cache)")
    p.add_argument("--coding-mode", choices=["v1", "as-is"], default="v1",
                   help="v1: build/verify the pre-09-19 coding cache used by the release (default)")
    p.add_argument("--seed", type=int, default=0, help="base seed for deterministic mode")
    p.add_argument("--legacy-random", action="store_true",
                   help="original seeding: salted hash() + unseeded NeoRadium TDL (not reproducible)")
    p.add_argument("--timestamp", default=None, help="fixed timestamp folder name (default: now, per file)")
    p.add_argument("--workers", type=int, default=1, help="parallel (city, standard, MCS) units")
    p.add_argument("--no-manifest", action="store_true", help="do not write manifest.json")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    args = build_arg_parser().parse_args(argv)
    cfg = GenerationConfig(
        scenarios=args.cities, standards=args.standards, mcs=args.mcs, snr_levels=args.snr,
        mobilities=args.mobility, num_samples=args.num_samples, output_dir=args.out,
        deepmimo_cache_dir=args.deepmimo_cache, coding_cache_dir=args.coding_cache, coding_mode=args.coding_mode,
        seed_mode="legacy" if args.legacy_random else "deterministic", base_seed=args.seed,
        timestamp=args.timestamp, write_manifest=not args.no_manifest,
    )
    try:
        results = create_multi_city_dataset(cfg, workers=args.workers)
    except Exception as e:
        logger.error(f"❌ Critical error - terminating execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    n_files = sum(len(v) for v in results.values())
    logger.info(f"✅ Generated {n_files} files in {len(results)} units under {cfg.output_dir}")


if __name__ == "__main__":
    main()
