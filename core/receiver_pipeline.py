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

from .paths import get_spectrogram_base_dir

# Set up logging
logger = logging.getLogger(__name__)

SPECTROGRAM_BASE_DIR = str(get_spectrogram_base_dir())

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
    
    def __init__(self, cache_dir: str = "./deepmimo_cache"):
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
        
        # Check if file is a Git LFS pointer (not actual pickle file)
        with open(cache_file, 'rb') as check_f:
            first_line = check_f.readline().decode('utf-8', errors='ignore')
            if first_line.startswith('version https://git-lfs.github.com'):
                raise FileNotFoundError(
                    f"Channel data file is a Git LFS pointer. Please run:\n"
                    f"  cd {os.path.dirname(os.path.abspath(cache_file))}\n"
                    f"  git lfs pull\n"
                    f"to download the actual pickle files."
                )
        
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
    ) -> np.ndarray:
        """Apply Neoradium TDL channel using DeepMIMO cache data (no fallback)"""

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
            speed_mps=speed_mps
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
    
def create_multi_city_dataset():
    """Generate multi-city wireless dataset using new_LWM proven approach"""
    
    logger.info("🚀 Multi-City Wireless Dataset Generation")
    logger.info("   Method: new_LWM main_datagen.py --pretrain")
    logger.info("   Policy: No fallback, no normalization, fail fast")
    logger.info("   Mode: FAST TESTING (SNR 20dB, static, 32x32 only)")
    logger.info("   Note: Uncomment lines for full production generation")
    
    # Configuration: All scenarios with all standards
     #scenarios = ["city_1_losangeles"]  # Fast testing: single city (uncomment below for multi-city)
    scenarios = ["city_0_newyork", "city_1_losangeles", "city_2_chicago", "city_3_houston", "city_4_phoenix"]  # Full multi-city for production
    standards = ["WiFi", "LTE", "5G"]

    # Enhancement configuration
    apply_spectrogram_enhancement = False  # Disable enhancement to preserve absolute SNR information
         # Spectrogram configurations (new_LWM settings)
    square_configs = [
        (6160, 512, '128x128', {'nperseg': 32, 'noverlap': 24}),
    ]
    
     # Communication parameters
    #snr_levels = [0]  # Fast testing: only SNR 20dB (uncomment below for full range)
    snr_levels = [-5, 0, 5, 10, 15, 20, 25]  # Full range for production
    #speed_scenarios = {'static': 0}  # Fast testing: only static (uncomment below for full mobility)
    speed_scenarios = {'static': 0, 'pedestrian': 1.5, 'vehicular': 30}  # Full mobility for production
    
    logger.info(f"📊 Configuration Summary:")
    logger.info(f"   Scenarios: {len(scenarios)} cities")
    logger.info(f"   Standards: {standards}")
    logger.info(f"   Sizes: {[cfg[2] for cfg in square_configs]}")
    logger.info(f"   SNR range: {snr_levels[0]} to {snr_levels[-1]} dB")
    logger.info(f"   Mobility: {list(speed_scenarios.keys())}")
    
    # Import DatasetGenerator (now local)
    from .dataset_generator import DatasetGenerator
    
    # Configure to use only existing cache (no downloads)
    os.environ['DEEPMIMO_CACHE_ONLY'] = '1'
    
    all_results = {}
    
    # Process each scenario with all standards
    for scenario_name in scenarios:
        scenario_results = {}
        
        for assigned_standard in standards:
            logger.info(f"\n🏙️ Processing: {scenario_name} - {assigned_standard}")
            
            # Initialize DatasetGenerator
            dataset_gen = DatasetGenerator(
                output_dir=SPECTROGRAM_BASE_DIR,
                cache_dir="./deepmimo_cache"
            )
            
            # Configure for no normalization (preserve original signal power)
            dataset_gen.normalize_energy = False
            dataset_gen.use_absolute_noise = False
            dataset_gen.apply_pathloss_gain = False
            
            # Override SNR levels to match our requirements
            dataset_gen.snr_levels = [-5, 0, 5, 10, 15, 20, 25]
            
            # Force cache-only mode (no DeepMIMO downloads)
            dataset_gen.cache_only_mode = True
            
            # Use existing deepmimo cache for Neoradium TDL
            dataset_gen.use_cached_positions_only = True
            
            standard_results = {}
            
            # Generate each spectrogram configuration
            for vec_length, fft_size, size_desc, window_config in square_configs:
                logger.info(f"   📊 Generating {size_desc} spectrograms")
                
                # Use cached DeepMIMO data directly (bypass DeepMIMO loading)
                logger.info(f"      Using cached DeepMIMO data for {scenario_name}")
                
                # Create custom dataset using cached channel samples
                try:
                     # Load cached channel samples directly
                     cache_file = f"./deepmimo_cache/{scenario_name}_3p5_samples.pkl"
                     
                     # Add current directory to sys.path for pickle loading
                     import sys
                     if './core' not in sys.path:
                         sys.path.append('./core')
                     
                     with open(cache_file, 'rb') as f:
                         channel_samples = pickle.load(f)
                     
                     logger.info(f"      ✅ Loaded {len(channel_samples)} cached channel samples")
                     
                     # Use our own signal generator with cache
                     from .signal_generator import SignalGenerator
                     from .mcs_configs import MCSManager
                     
                     signal_gen = SignalGenerator()
                     signal_gen.set_standard(assigned_standard)
                     
                     mcs_manager = MCSManager()
                     mcs_configs = mcs_manager.get_mcs_configs(assigned_standard)
                     
                     # Generate signals for this standard
                     result = {}
                    
                     for config in mcs_configs:
                        # Generate signal with cached channel coding
                        signals, labels = signal_gen.generate_mcs_signals(
                            mcs_name=config.mcs_name,
                            num_signals=1000,  # 1000 samples
                            vec_length=vec_length,
                            standard=assigned_standard
                        )
                        
                        if signals:
                            # Initialize channel processor
                            channel_processor = ChannelProcessor()
                            
                            # Process each SNR and doppler combination
                            for snr_db in snr_levels:
                                for doppler_profile in speed_scenarios.keys():
                                    
                                    # Generate spectrograms with channel effects
                                    spectrograms = []
                                    
                                    # Use all 1000 signals with channel diversity
                                    num_samples = len(signals)  # 1000 signals
                                    
                                    # Set seed for consistent channel selection per scenario only
                                    channel_seed = hash(scenario_name) % (2**32)
                                    random.seed(channel_seed)
                                    
                                    selected_channels = random.sample(channel_samples, min(num_samples, len(channel_samples)))
                                    
                                    for sample_idx in range(num_samples):  # Process all 1000 samples
                                        try:
                                            # Select TX signal and channel
                                            tx_signal = signals[sample_idx % len(signals)]
                                            channel_sample = selected_channels[sample_idx % len(selected_channels)]
                                            
                                            # Apply TDL channel stabilization margin
                                            margin_length = 2000
                                            total_needed = vec_length + margin_length
                                            
                                            if len(tx_signal) >= total_needed:
                                                signal_with_margin = tx_signal[:total_needed]
                                            else:
                                                signal_with_margin = np.tile(tx_signal, (total_needed // len(tx_signal)) + 1)[:total_needed]
                                            
                                            # Apply Neoradium TDL channel with consistent noise seed
                                            noise_seed = hash((scenario_name, assigned_standard, config.mcs_name, sample_idx)) % (2**32)
                                            rx_signal_with_margin = channel_processor.apply_neoradium_channel_with_cache(
                                                signal_with_margin,
                                                channel_sample,
                                                assigned_standard,
                                                doppler_profile,
                                                snr_db,
                                                scenario_name=scenario_name,
                                                noise_seed=noise_seed,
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
                                                target_size=128,
                                                apply_enhancement=apply_spectrogram_enhancement
                                            )
                                            
                                            spectrograms.append(spectrogram)
                                            
                                            if (sample_idx + 1) % 100 == 0:
                                                logger.info(f"            📈 {config.mcs_name} {snr_db}dB {doppler_profile}: {sample_idx + 1}/{num_samples}")
                        
                                        except Exception as e:
                                            logger.error(f"Error processing sample {sample_idx}: {e}")
                                            raise RuntimeError(f"Channel processing failed: {e}")
                                    
                                    # Save individual file per config
                                    if spectrograms:
                                        from datetime import datetime
                                        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                                        
                                        # Convert rate to folder format
                                        if config.code_rate == 1/3:
                                            rate_str = "rate1-3"
                                        elif config.code_rate == 1/2:
                                            rate_str = "rate1-2"
                                        elif config.code_rate == 2/3:
                                            rate_str = "rate2-3"
                                        elif config.code_rate == 3/4:
                                            rate_str = "rate3-4"
                                        elif config.code_rate == 5/6:
                                            rate_str = "rate5-6"
                                        else:
                                            rate_str = f"rate{config.code_rate:.3f}".replace(".", "-")
                                        
                                        spectrogram_config = channel_processor.spectrogram_configs.get(
                                            assigned_standard,
                                            channel_processor.spectrogram_configs['default']
                                        )
                                        window_label = f"win{spectrogram_config.nperseg}_ovlp{spectrogram_config.noverlap}"

                                        folder_path = os.path.join(
                                            SPECTROGRAM_BASE_DIR,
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
                                        
                                        file_size = os.path.getsize(file_path) / (1024*1024)
                                        logger.info(f"            💾 {config.mcs_name} {snr_db}dB {doppler_profile}: {file_size:.1f}MB, {len(spectrograms)} spectrograms")

                                        # Append summary to global SNR log for later normalization use
                                        log_entry = (
                                            f"{scenario_name},{assigned_standard},{config.mcs_name},{rate_str},"
                                            f"{snr_db},{doppler_profile},{len(spectrograms)},"
                                            f"{stats['mean']:.6f},{stats['std']:.6f},{stats['min']:.6f},{stats['max']:.6f},"
                                            f"{spectrogram_config.sample_rate:.2f},{spectrogram_config.nperseg},{spectrogram_config.noverlap}\n"
                                        )
                                        log_dir = os.path.join(SPECTROGRAM_BASE_DIR, "logs")
                                        os.makedirs(log_dir, exist_ok=True)
                                        log_path = os.path.join(log_dir, "snr_statistics.csv")
                                        if not os.path.exists(log_path):
                                            with open(log_path, 'w') as log_file:
                                                log_file.write(
                                                    "scenario,standard,mcs,code_rate,snr_db,doppler,num_samples,mean,std,min,max,sample_rate_hz,nperseg,noverlap\n"
                                                )
                                        with open(log_path, 'a') as log_file:
                                            log_file.write(log_entry)
                            
                            # Create result summary
                            result[f"{config.mcs_name}"] = {
                                'generated': True,
                                'num_conditions': len(snr_levels) * len(speed_scenarios)
                            }
                    
                except Exception as cache_error:
                     logger.error(f"      ❌ Cache-based generation failed: {cache_error}")
                     raise RuntimeError(f"Failed to use cached data for {scenario_name}")
                
                # Strict validation (no fallback)
                if not result:
                     error_msg = f"Dataset generation failed: {scenario_name}-{assigned_standard}-{size_desc}"
                     logger.error(f"   ❌ {error_msg}")
                     raise RuntimeError(error_msg)
                
                standard_results[size_desc] = result
                logger.info(f"   ✅ {size_desc} completed")
            
            scenario_results[assigned_standard] = standard_results
        
        all_results[scenario_name] = scenario_results
    
    return all_results

def main():
    """Main execution function"""
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    logger.info("🚀 Enhanced Multi-City Wireless Dataset Generator")
    logger.info("   Implementation: new_LWM main_datagen.py --pretrain")
    logger.info("   Features: No fallback, no normalization, fail fast")
    
    try:
        # Generate dataset
        results = create_multi_city_dataset()
        
        # Generate summary statistics
        if results:
            total_scenarios = len(results)
            total_combinations = sum(
                len(scenario_data) * len(list(scenario_data.values())[0]) 
                for scenario_data in results.values() 
                if scenario_data
            )
            
            logger.info(f"\n📊 Generation Summary:")
            logger.info(f"   ✅ Scenarios: {total_scenarios}")
            logger.info(f"   ✅ Standard-size combinations: {total_combinations}")
            logger.info(f"   ✅ Expected samples per config: 1000")
            logger.info(f"   ✅ Storage: {SPECTROGRAM_BASE_DIR}/")
            
            logger.info(f"\n🎯 Generated Structure:")
            for scenario, scenario_data in results.items():
                standards_generated = list(scenario_data.keys())
                logger.info(f"   {scenario}: {standards_generated}")
            
            logger.info("\n✅ Multi-city wireless dataset generation successful!")
        else:
            logger.error("❌ No datasets generated")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"❌ Critical error - terminating execution")
        logger.error(f"   Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
    
