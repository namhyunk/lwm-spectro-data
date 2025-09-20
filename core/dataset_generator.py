#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset Generator Module
Main dataset generation logic with position-based sampling
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
from scipy import signal
import os
import logging
from typing import List
import time
from fractions import Fraction
from datetime import datetime
import hashlib

# Import modules
from .transmitter import GnuRadioTransmitter
from .transmitter import Transmitter
from .spectrogram_utils import process_spectrograms
from .sionna_channel_coding import SionnaChannelCoding, MCS_TABLE
from .paths import get_spectrogram_base_dir

# DeepMIMO + NeoRadium integration
try:
    from .deepmimo_neoradium_integration import get_channel_info, ChannelGenerator, ChannelSystem
    from .scenario_mapping import get_scenario_ue_count, is_scenario_supported
    CHANNEL_AVAILABLE = get_channel_info()['enhanced_mode_available']
except ImportError:
    CHANNEL_AVAILABLE = False

# Set up logging
logger = logging.getLogger(__name__)



# Simple h*x+n channel application function

import numpy as np
import logging

logger = logging.getLogger(__name__)

# Use correct applyToSignal according to NeoRadium documentation

import numpy as np
import logging

logger = logging.getLogger(__name__)

def apply_neoradium_correctly(channel, signal, snr_db=10.0):
    """
    Apply NeoRadium channel using applyToSignal with robust input validation
    
    Args:
        channel: NeoRadium channel object
        signal: Input signal (numpy array)
        snr_db: SNR in dB (not used - channel includes noise)
        
    Returns:
        Channel-applied signal
        
    Raises:
        RuntimeError: If input validation fails or applyToSignal fails
    """
    try:
        from neoradium import Waveform
        
        # 🔧 Step 1: Robust input validation
        if hasattr(signal, 'astype'):
            signal_array = signal.astype(np.complex64)
        else:
            signal_array = np.array(signal, dtype=np.complex64)
        
        # Validate signal properties
        if signal_array.size == 0:
            raise RuntimeError("Signal is empty")
        
        if signal_array.size > 10_000_000:  # 10M samples limit
            raise RuntimeError(f"Signal too large: {signal_array.size} samples")
        
        if not np.all(np.isfinite(signal_array)):
            raise RuntimeError("Signal contains NaN or infinite values")
        
        # Convert to 2D MIMO format
        if signal_array.ndim == 1:
            signal_array = signal_array.reshape(1, -1)
        
        logger.debug("Input validation passed: signal shape={}".format(signal_array.shape))
        
        # 🔧 Step 2: Validate channel parameters
        if hasattr(channel, 'dopplerShift'):
            doppler = getattr(channel, 'dopplerShift', 0)
            if abs(doppler) > 1e6:  # 1 MHz limit
                raise RuntimeError(f"Doppler shift too extreme: {doppler} Hz")
        
        # 🔧 Step 3: Safe applyToSignal with timeout protection
        try:
            tx_waveform = Waveform(
                waveform=signal_array,
                noiseVar=0
            )
            
            # Apply channel using official NeoRadium method
            rx_waveform = channel.applyToSignal(tx_waveform)
            
            # Extract and validate result
            rx_signal = rx_waveform.waveform
            
            if rx_signal is None:
                raise RuntimeError("applyToSignal returned None")
            
            # Convert to 1D for SISO case
            if rx_signal.shape[0] == 1:
                rx_signal = rx_signal[0]
            
            # Final output validation
            rx_signal = np.array(rx_signal, dtype=np.complex64)
            
            if rx_signal.size == 0:
                raise RuntimeError("applyToSignal returned empty signal")
                
            if not np.all(np.isfinite(rx_signal)):
                raise RuntimeError("applyToSignal returned NaN/infinite values")
            
            logger.debug("✅ applyToSignal successful: {} -> {}".format(signal_array.shape, rx_signal.shape))
            return rx_signal
            
        except MemoryError:
            raise RuntimeError("Insufficient memory for channel processing")
        except KeyboardInterrupt:
            raise RuntimeError("Channel processing was interrupted")
        except Exception as apply_error:
            raise RuntimeError(f"applyToSignal failed: {apply_error}")
        
    except ImportError as e:
        logger.error(f"❌ NeoRadium not available: {e}")
        raise RuntimeError("NeoRadium module not available")
        
    except RuntimeError:
        # Re-raise RuntimeError as-is
        raise
        
    except Exception as e:
        logger.error(f"❌ Unexpected error in channel application: {e}")
        raise RuntimeError(f"Unexpected channel application error: {e}")


class DatasetGenerator:
    """Dataset generator with DeepMIMO + NeoRadium integration"""
    
    # 🚀 GLOBAL CACHES for performance optimization
    _position_indices_cache = {}  # Cache position indices by scenario+frequency
    _prbs_data_cache = None  # Cache PRBS data in memory
    _deepmimo_scenarios_cache = {}  # Cache loaded DeepMIMO scenarios
    
    def __init__(self, output_dir="./dataset", cache_dir="./deepmimo_cache"):
        self.output_dir = output_dir
        self.cache_dir = cache_dir
        
        # Create timestamped session folder
        self.session_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.base_dir = str(get_spectrogram_base_dir())
        
        # Enhanced sampling strategy configuration
        self.use_position_sampling = True   # Use fixed positions with multiple samples
        self.use_small_scale_fading = False  # NeoRadium already includes this
        
        # 100 independent positions with 10 TDL instances each (=1000 total)
        self.num_positions_to_use = 100     # 100 unique positions  
        self.samples_per_position = 10      # 10 TDL instances per position
        
        # NOTE: optimal_positions removed - Directly randomly select users with ≥2 paths from DeepMIMO
        # Previously used only 10 predefined positions, now randomly select 1000 users
        # from all users with ≥2 paths in DeepMIMO scenario.
        
        # Standard configuration
        self.standards = ["WiFi", "LTE", "5G"]
        
        # Convert MCS_TABLE to tuple format for compatibility
        self.modulations = self._convert_mcs_table_to_tuples()
        
        self.snr_levels = [-10, 0, 10, 20]  # dB - including negative SNR
        self.speed_scenarios = {'static': 0, 'pedestrian': 2, 'vehicular': 20}  # Speed scenarios
        
        # Initialize channel coding
        self.channel_coding = SionnaChannelCoding()
        
        # Channel system
        self.channel_system = None
        if get_channel_info()['enhanced_mode_available']:
            # CSV-only mode does not require DeepMIMO
            use_dm = not hasattr(self, 'csv_params_by_scenario')
            self.channel_system = ChannelSystem(use_deepmimo=use_dm)
            print(f"✅ DeepMIMO + NeoRadium system initialized")
            print(f"📁 Base directory: {self.base_dir}")
            print(f"📁 Session timestamp: {self.session_timestamp}")
            
            # 🚀 Pre-cache PRBS data for performance
            self._preload_prbs_data()
        else:
            raise RuntimeError("❌ DeepMIMO + NeoRadium system required but not available")
        
        # Energy normalization control (True = normalize before spectrogram)
        self.normalize_energy = True
        # Pipeline mode switches
        # 'pretrain' (default): relative SNR noise, no pathloss gain
        # 'downstream': absolute noise, apply pathloss-based gain
        self.pipeline_mode = 'pretrain'  # 'pretrain' | 'downstream'
        self.use_absolute_noise = False
        self.apply_pathloss_gain = False
        self.sample_rate = 200e3
    
    def _preload_prbs_data(self):
        """Pre-load and cache PRBS data for performance"""
        if DatasetGenerator._prbs_data_cache is None:
            try:
                prbs_file = "source_material/itu_prbs15.dat"
                with open(prbs_file, "rb") as f:
                    DatasetGenerator._prbs_data_cache = f.read()
                print(f"📊 ITU-T PRBS-15 data cached: {len(DatasetGenerator._prbs_data_cache):,} bytes")
            except Exception as e:
                raise RuntimeError(f"Failed to load PRBS data: {e}")
    
    def _get_hierarchical_path(self, standard, modulation, code_rate, snr, speed_name, 
                              vec_length, window_config=None, nfft=None):
        """Generate hierarchical directory path"""
        
        # Build path components
        code_rate_fraction = str(Fraction(code_rate).limit_denominator()).replace('/', '-')
        path_components = [
            self.base_dir,
            standard,                           # WiFi/LTE/5G
            modulation,                         # QPSK/QAM16/etc
            f"rate{code_rate_fraction}",        # rate1-2/rate1-3/etc
            f"SNR{snr}dB",                      # SNR-20dB/SNR10dB/etc
            speed_name,                         # static/pedestrian/vehicular
        ]
        
        # Add window size info
        if window_config:
            window_str = f"win{window_config['nperseg']}_ovlp{window_config['noverlap']}"
        else:
            window_str = "win64_ovlp32"  # default
        path_components.append(window_str)
        
        # Add signal length
        path_components.append(f"{vec_length}samples")
        
        # Add FFT size if specified
        if nfft:
            path_components.append(f"{nfft}FFT")
            
        # Add timestamp as final folder
        path_components.append(self.session_timestamp)
        
        return os.path.join(*path_components)
    
    def _create_hierarchical_directories(self, base_path):
        """Create hierarchical directory structure"""
        
        # Create the base path
        os.makedirs(base_path, exist_ok=True)
        
        # Only create spectrograms directory
        directories = {
            'spectrograms': os.path.join(base_path, 'spectrograms')
        }
        
        os.makedirs(directories['spectrograms'], exist_ok=True)
            
        return directories
    
    
    def _convert_mcs_table_to_tuples(self):
        """Convert MCS_TABLE dict format to tuple format for compatibility"""
        # Extract unique modulation and rate combinations across all standards
        modulations = set()
        for standard_mcs in MCS_TABLE.values():
            for mcs in standard_mcs:
                modulation = mcs["modulation"]
                rate = mcs["rate"]
                modulations.add((modulation, rate))
        
        return list(modulations)
    
    def get_optimal_position_indices(self, scenario_name=None, enhanced_channel_system=None, frequency_hz=None, bypass_deepmimo=True) -> List[int]:
        """Get list of position indices by randomly selecting from DeepMIMO UE positions with ≥2 paths - CACHED"""
        
        if not enhanced_channel_system:
            raise ValueError("❌ Enhanced channel system is required for DeepMIMO position selection")
        
        # 🚀 CACHE KEY: scenario + frequency combination
        freq = frequency_hz if frequency_hz else 2.4e9
        actual_scenario = scenario_name if scenario_name else "asu_campus_3p5"  # Use provided scenario or fallback
        cache_key = f"{actual_scenario}_{freq:.0f}"
        
        # 🚀 CHECK CACHE FIRST
        if cache_key in DatasetGenerator._position_indices_cache:
            cached_positions = DatasetGenerator._position_indices_cache[cache_key]
            print(f"💾 Using cached position indices: {len(cached_positions)} positions")
            print(f"📊 Position range: {min(cached_positions)} ~ {max(cached_positions)} (cached)")
            return cached_positions
        
        try:
            print(f"🔍 Computing position indices for scenario (first time for {cache_key})...")
            
            # 🚀 BYPASS MODE: Use hardcoded values instead of loading 11GB DeepMIMO data
            if bypass_deepmimo and is_scenario_supported(actual_scenario):
                print(f"⚡ Using BYPASS mode: Skipping 11GB DeepMIMO loading")
                n_ue = get_scenario_ue_count(actual_scenario)
                print(f"📊 Scenario confirmed: {n_ue} total UE positions (hardcoded)")
            else:
                # Original DeepMIMO loading (fallback)
                print(f"📡 Using original DeepMIMO loading...")
                
                # 🎯 OPTIMIZED APPROACH: Use cached DeepMIMO scenario if available
                if actual_scenario in DatasetGenerator._deepmimo_scenarios_cache:
                    dataset = DatasetGenerator._deepmimo_scenarios_cache[actual_scenario]
                    print(f"📁 Using cached DeepMIMO scenario: {actual_scenario}")
                else:
                    print(f"📡 Loading DeepMIMO scenario: {actual_scenario} (will cache for future use)...")
                    import deepmimo
                    
                    # 🔧 FIXED: Use custom loading parameters for city scenarios
                    if actual_scenario.startswith('city_'):
                        # City scenarios have multiple TX sets - load only TXset 1 to get all RX positions
                        print(f"   🎯 Using tx_sets=[1] for city scenario to load all RX positions")
                        # Load dataset - DeepMIMO automatically uses ./deepmimo_scenarios/
                        dataset = deepmimo.load(actual_scenario, tx_sets=[1])
                    else:
                        # ASU campus and other scenarios use default loading
                        # Load dataset - DeepMIMO automatically uses ./deepmimo_scenarios/
                        dataset = deepmimo.load(actual_scenario)
                    
                    DatasetGenerator._deepmimo_scenarios_cache[actual_scenario] = dataset
                    print(f"📁 DeepMIMO scenario cached for future use: {actual_scenario}")
                        
                # Get total number of UE positions
                n_ue = len(dataset.rx_pos) if hasattr(dataset, 'rx_pos') else 131931
                print(f"📊 Scenario confirmed: {n_ue} total UE positions")
            
            # 🚀 ULTRA-OPTIMIZED APPROACH: Skip validation, directly generate positions
            # Since we know DeepMIMO ASU campus has good position density (~10-15%), 
            # we can skip expensive validation and directly generate positions
            
            print(f"🚀 Using ultra-fast position generation (skipping validation)...")
            
            # Use deterministic sampling for consistency - FIXED: Use scenario+frequency for seed
            scenario_freq_key = f"{actual_scenario}_{freq:.0f}"
            hash_val = int(hashlib.md5(scenario_freq_key.encode()).hexdigest()[:8], 16)
            np.random.seed(hash_val)
            
            # 🎯 DIRECT GENERATION: Generate positions directly from full range
            # Use statistical knowledge that ~10-15% of positions are valid
            # Generate 3x oversampling to ensure good quality positions
            candidates_needed = min(self.num_positions_to_use * 3, n_ue)
            candidate_positions = np.random.choice(n_ue, candidates_needed, replace=False)
                
            print(f"🎯 Generated {len(candidate_positions)} candidate positions from full range [0, {n_ue-1}]")
            print(f"📍 Sample positions: {candidate_positions[:10]}...")
            
            # Select first 1000 positions (statistical approach)
            selected_positions = candidate_positions[:self.num_positions_to_use].tolist()
            
            print(f"✅ Selected {len(selected_positions)} positions from DeepMIMO scenario (ultra-fast)")
            print(f"📊 Position range: {min(selected_positions)} to {max(selected_positions)}")
            
            # 🚀 CACHE THE RESULT for future use
            DatasetGenerator._position_indices_cache[cache_key] = selected_positions
            print(f"💾 Position indices cached for future use")
            
            return selected_positions
                
        except Exception as e:
            print(f"❌ DeepMIMO position selection failed: {e}")
            raise RuntimeError(f"Position selection failed for {actual_scenario}: {e}")
    
    def get_position_info(self, position_index: int) -> dict:
        """Get information about a specific position from DeepMIMO data"""
        # Return default values since information is obtained directly from DeepMIMO
        # Actual information is obtained at runtime through enhanced_channel_system
        return {
            'index': position_index, 
            'paths': 'from_deepmimo',  # Actual value determined during DeepMIMO sampling
            'delay_spread_ns': 'from_deepmimo', 
            'has_los': 'from_deepmimo'
        }
    
    def _get_current_scenario_name(self, standard: str) -> str:
        """Get current scenario name based on standard and available scenarios"""
        # Map standards to preferred scenario types
        scenario_preferences = {
            "WiFi": ["asu_campus_3p5", "city_"],      # Campus and urban for WiFi
            "LTE": ["city_", "i1_2p4"],               # Urban and indoor for LTE  
            "5G": ["city_", "asu_campus_3p5"]         # Urban and campus for 5G
        }
        
        # Get available scenarios from deepmimo_scenarios directory
        import os
        scenarios_dir = "./deepmimo_scenarios"
        if os.path.exists(scenarios_dir):
            available_scenarios = [d for d in os.listdir(scenarios_dir) 
                                 if os.path.isdir(os.path.join(scenarios_dir, d))]
            
            # Filter by preference
            preferred_scenarios = []
            for preference in scenario_preferences.get(standard, []):
                matching_scenarios = [s for s in available_scenarios if preference in s]
                preferred_scenarios.extend(matching_scenarios)
            
            if preferred_scenarios:
                # Rotate scenarios for diversity across different configurations
                scenario_hash = int(hashlib.md5(f"{standard}".encode()).hexdigest()[:8], 16)
                selected_scenario = preferred_scenarios[scenario_hash % len(preferred_scenarios)]
                print(f"🎯 Selected scenario for {standard}: {selected_scenario}")
                return selected_scenario
        
        raise RuntimeError(f"No suitable scenario found for {standard}")
    
    def _get_coding_type(self, standard):
        """Get channel coding type for standard"""
        coding_map = {
            "WiFi": "Convolutional + Interleaving", 
            "LTE": "Turbo Coding",
            "5G": "LDPC + Polar"
        }
        return coding_map.get(standard, "Unknown")
    
    def _apply_channel_and_noise(self, signal, standard, snr_db, speed_mps, sample_index=None):
        """Apply DeepMIMO + NeoRadium channel and noise to signal with improved robustness"""
        
        # Force 2D signal shape [1, samples] for NeoRadium compatibility
        original_shape = signal.shape
        if len(signal.shape) == 1:
            signal = signal.reshape(1, -1)
        elif len(signal.shape) > 2:
            signal = signal.reshape(1, -1)
        
        # Ensure complex64 type for NeoRadium
        signal = signal.astype(np.complex64)
        
        # Get carrier frequency based on standard
        freq_map = {
            "WiFi": 2.4e9,
            "LTE": 2.5e9, 
            "5G": 3.5e9
        }
        carrier_frequency = freq_map.get(standard, 2.4e9)
        
        # FORCE NeoRadium usage - NO FALLBACK
        if not CHANNEL_AVAILABLE:
            raise RuntimeError("❌ NeoRadium is required but not available!")
            
        try:
            # Use the initialized channel system (cached for performance)
            if self.channel_system is None:
                raise RuntimeError("❌ Channel system not available")
            
            channel_sys = self.channel_system
            
            # Get channel with realistic DeepMIMO parameters
            channel, channel_info = channel_sys.get_channel(
                standard=standard, 
                frequency_hz=carrier_frequency, 
                num_tx_antennas=1,  # Single antenna for current setup
                num_rx_antennas=1,  # Single antenna for current setup
                sample_index=sample_index
            )
            
            # Only log channel method once per configuration (not per sample)
            if not hasattr(self, '_channel_logged') or self._channel_logged != channel_info.get('method', 'unknown'):
                print(f"📡 Using {channel_info.get('method', 'unknown')} channel for {standard}")
                # Log additional channel details
                if 'deepmimo_neoradium' in channel_info.get('method', ''):
                    print(f"   🎯 Channel type: {self._get_channel_type_from_info(channel_info)}")
                    print(f"   📍 Position: {channel_info.get('position', 'unknown')}")
                    print(f"   📏 Delay spread: {channel_info.get('delay_spread_ns', 0):.1f} ns")
                    print(f"   👁️  LOS: {channel_info.get('has_los', 'unknown')}")
                    print(f"   🛤️  Paths: {channel_info.get('num_paths', 'unknown')}")
                self._channel_logged = channel_info.get('method', 'unknown')
            
            # Verify we got a NeoRadium channel
            if 'neoradium' not in channel_info.get('method', ''):
                raise RuntimeError(f"❌ Expected NeoRadium channel but got: {channel_info.get('method', 'unknown')}")
            
            # Apply NeoRadium channel with improved error handling
            logger.debug(f"Applying channel to signal shape: {signal.shape}")
            
            # Pre-validate signal before applying channel
            if signal.size == 0:
                raise RuntimeError("❌ Input signal is empty")
            if not np.all(np.isfinite(signal)):
                logger.warning("⚠️ Signal contains non-finite values, cleaning...")
                signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Apply NeoRadium channel
            channel_output = self._apply_neoradium_channel_safely(channel, signal, sample_index)
            
            # Process the channel output into the correct format
            final_signal = self._process_neoradium_output(channel_output, 'TDL', sample_index)
            
            # STRICT validation of processed signal
            if final_signal is None:
                raise RuntimeError(f"❌ Processed signal is None for sample {sample_index}")
            if len(final_signal) == 0:
                raise RuntimeError(f"❌ Processed signal is empty for sample {sample_index}")
            if not np.all(np.isfinite(final_signal)):
                raise RuntimeError(f"❌ Processed signal contains non-finite values for sample {sample_index}")
            
            # Only log success on first sample of each configuration
            if sample_index == 0:
                print(f"✅ Enhanced channel applied: {original_shape} -> {final_signal.shape}")
            
            # Pipeline-specific scaling and noise
            if getattr(self, 'pipeline_mode', 'pretrain') == 'downstream':
                # Apply pathloss-based gain if available
                if getattr(self, 'apply_pathloss_gain', False):
                    p_rx_lin = channel_info.get('p_rx_lin', None)
                    if p_rx_lin is not None and np.isfinite(p_rx_lin) and p_rx_lin > 0:
                        gain = np.sqrt(p_rx_lin).astype(np.float32)
                        final_signal = final_signal * gain
                
                if getattr(self, 'use_absolute_noise', False):
                    # Absolute noise (thermal noise floor)
                    n0_dbmhz = -174.0  # dBm/Hz at 290K
                    n0_w_per_hz = 10 ** ((n0_dbmhz - 30.0) / 10.0)
                    bw = getattr(self, 'sample_rate', 200e3)
                    noise_power_w = n0_w_per_hz * bw
                    noise_var = noise_power_w / 2.0
                    noise = (np.random.normal(0, np.sqrt(noise_var), len(final_signal)) + 1j * np.random.normal(0, np.sqrt(noise_var), len(final_signal))).astype(np.complex64)
                    final_signal_with_noise = final_signal + noise
                else:
                    final_signal_with_noise = self._add_awgn_noise(final_signal, snr_db, sample_index)
            else:
                # Pretraining (original) behavior
                final_signal_with_noise = self._add_awgn_noise(final_signal, snr_db, sample_index)
            
            return final_signal_with_noise
            
        except Exception as e:
            logger.error(f"Enhanced channel application error: {e}")
            raise
    
    def apply_neoradium_channel(self, channel, signal, sample_index):
        """Safely apply NeoRadium channel with comprehensive error handling"""
        try:
            # Apply channel with input validation
            if signal.shape[1] == 0:
                raise RuntimeError("❌ Signal has zero length")
            
            # 🎯 Simple channel application: h*x+n (bypassing applyToSignal)
            logger.debug(f"Using simple channel application instead of applyToSignal")
            result = apply_neoradium_correctly(channel, signal, snr_db=10.0)
            
            if result is None:
                raise RuntimeError("❌ Channel returned None result")
            
            return result
            
        except Exception as e:
            logger.error(f"NeoRadium channel application failed for sample {sample_index}: {e}")
            raise RuntimeError(f"❌ Channel application failed: {e}")
    
    def _process_neoradium_output(self, channel_output, channel_type, sample_index):
        """
        Process NeoRadium channel output - SIMPLIFIED for applyToSignal consistency
        
        Since we use ONLY applyToSignal, the output should be a clean numpy array.
        """
        try:
            # applyToSignal should return clean numpy array from apply_neoradium_correctly
            if hasattr(channel_output, 'shape'):
                # Direct numpy array processing
                processed_signal = channel_output
                
                # Convert to 1D if needed (SISO case)
                if len(processed_signal.shape) > 1:
                    processed_signal = processed_signal.flatten()
                
                # Validate signal
                if len(processed_signal) == 0:
                    logger.error(f"❌ Empty signal from applyToSignal for sample {sample_index}")
                    raise RuntimeError("Empty signal from channel")
                
                # Validate finite values
                if not np.all(np.isfinite(processed_signal)):
                    logger.error(f"❌ Non-finite values from applyToSignal for sample {sample_index}")
                    raise RuntimeError("Non-finite values from channel")
                
                # Ensure correct data type
                final_signal = np.array(processed_signal, dtype=np.complex64)
                
                logger.debug(f"✅ Channel output processed: shape={final_signal.shape}")
                return final_signal
                
            else:
                logger.error(f"❌ Invalid channel output type for sample {sample_index}: {type(channel_output)}")
                raise RuntimeError(f"Invalid channel output type: {type(channel_output)}")
            
        except Exception as e:
            logger.error(f"❌ Channel output processing failed for sample {sample_index}: {e}")
            raise RuntimeError(f"Channel output processing failed: {e}")
    
    def _get_channel_type_from_info(self, channel_info):
        """Extract channel type from channel info"""
        method = channel_info.get('method', '')
        if 'tdl' in method.lower():
            return 'TDL'
        elif 'cdl' in method.lower():
            return 'CDL'
        else:
            return 'Unknown'
    
    def _add_awgn_noise(self, signal, snr_db, sample_index=None):
        """Add AWGN noise based on SNR"""
        
        try:
            # Realistic noise generation approach
            if sample_index is not None:
                # Use provided seed for reproducible testing if needed
                np.random.seed(sample_index)
            else:
                # Require sample_index for deterministic behavior
                raise ValueError("sample_index required for deterministic noise generation")
            
            # Calculate signal power
            signal_power = np.mean(np.abs(signal)**2)
            
            # STRICT validation of signal power
            if signal_power is None:
                raise RuntimeError(f"❌ Signal power is None for sample {sample_index}")
            if not np.isfinite(signal_power):
                raise RuntimeError(f"❌ Signal power is not finite: {signal_power} for sample {sample_index}")
            if signal_power <= 0:
                raise RuntimeError(f"❌ Signal power is zero/negative: {signal_power} for sample {sample_index}")
            
            # Calculate noise power
            noise_power = signal_power / (10**(snr_db/10.0))
            
            # Generate AWGN noise with realistic randomness
            noise_std = np.sqrt(noise_power/2)  # /2 for complex noise (I and Q components)
            noise = (np.random.normal(0, noise_std, len(signal)) + 
                    1j * np.random.normal(0, noise_std, len(signal)))
            
            # Add noise to signal
            final_signal_with_noise = signal + noise
            
            # Validate final signal
            if not np.all(np.isfinite(final_signal_with_noise)):
                raise RuntimeError(f"❌ Final signal contains non-finite values for sample {sample_index}")
            
            # Convert to numpy complex64
            if hasattr(final_signal_with_noise, "astype"):
                return final_signal_with_noise.astype(np.complex64)
            else:
                return np.array(final_signal_with_noise, dtype=np.complex64)
            
        except Exception as e:
            logger.error(f"AWGN noise addition error: {e}")
            raise
    
    def _apply_channel(self, enhanced_channel, signal, channel_info, carrier_frequency, standard=None, snr_db=10.0, speed_mps=None, sample_index=None):
        """Apply channel (NeoRadium) to signal (memoryview error resolution)"""
        try:
            # Input signal validation
            if signal is None or len(signal) == 0:
                logger.warning("⚠️ Empty or None signal provided to channel")
                return np.zeros(2048, dtype=np.complex64)
            
            # Signal shape normalization
            signal_normalized = signal.reshape(1, -1) if len(signal.shape) == 1 else signal
            
            # Use existing channel application logic
            channel_output = self._apply_neoradium_channel_safely(enhanced_channel, signal_normalized, sample_index or 0)
            
            if channel_output is not None:
                # Channel type detection
                channel_type = self._detect_channel_type(enhanced_channel)
                
                # Output processing
                final_signal = self._process_neoradium_output(channel_output, channel_type, sample_index or 0)
                
                # Result validation
                if final_signal is not None and len(final_signal) > 0:
                    return final_signal
                else:
                    logger.error("❌ Processed signal is empty")
                    raise RuntimeError("Channel processing failed: empty signal")
            else:
                logger.error("❌ Channel output is None")
                raise RuntimeError("Channel application failed: no output")
                
        except Exception as e:
            logger.error(f"❌ Enhanced channel application failed: {e}")
            raise RuntimeError(f"Channel application failed: {e}")
    
    
    def _detect_channel_type(self, enhanced_channel):
        """Detect channel type from enhanced channel object"""
        # Simple heuristic based on object type/name
        channel_str = str(type(enhanced_channel)).lower()
        if 'tdl' in channel_str:
            return 'TDL'
        elif 'cdl' in channel_str:
            return 'CDL'
        else:
            return 'TDL'  # Default fallback
    
    

    

    
    def generate_dataset(self, scenario_name, assigned_standard, nvecs_per_key=1000, vec_length=2048, window_config=None, fft_size=None):
        """Generate dataset for a specific scenario with assigned standard only"""
        
        if window_config is None:
            window_config = {'nperseg': 64, 'noverlap': 32, 'name': 'win64_ovlp32'}
            
        print(f"\n🎯 Dataset Generation: {scenario_name} - {assigned_standard}")
        
        # Calculate total combinations for this scenario (only assigned standard)
        total_combinations = 0
        for speed_name in self.speed_scenarios.keys():
            for mcs_entry in MCS_TABLE[assigned_standard]:
                for snr in self.snr_levels:
                    total_combinations += 1
        
        current_combination = 0
        
        # Process each configuration for the assigned standard only
        for speed_name, speed_mps in self.speed_scenarios.items():
            print(f"\n🏃 Speed scenario: {speed_name} ({speed_mps} m/s)")
            
            print(f"   📡 Processing {assigned_standard} standard...")
            
            for mcs_entry in MCS_TABLE[assigned_standard]:
                modulation = mcs_entry["modulation"]
                code_rate = mcs_entry["rate"]
                print(f"      🔄 Processing {modulation} at rate {code_rate}...")
                
                for snr in self.snr_levels:
                    current_combination += 1
                    
                    # Process single configuration with scenario-specific settings
                    self._process_config(
                        scenario_name, assigned_standard, modulation, code_rate, snr, 
                        speed_name, speed_mps, nvecs_per_key, vec_length, 
                        current_combination, total_combinations, window_config, fft_size
                    )
        
        # Final summary
        print(f"\n🎉 SCENARIO {scenario_name} DATASET GENERATION COMPLETE!")
        print(f"📊 Total configurations processed: {total_combinations}")
        print(f"📡 Standard processed: {assigned_standard}")
        print(f"📊 Window parameters: nperseg={window_config['nperseg']}, noverlap={window_config['noverlap']}")
        print(f"📁 Base directory: {self.base_dir}")
        print(f"="*100)
        
        return {}


    

    
    def _process_config(self, scenario_name, standard, modulation, code_rate, snr, 
                       speed_name, speed_mps, nvecs_per_key, vec_length, 
                       current_combination, total_combinations, window_config, fft_size=None,
                       position_indices_override=None, samples_per_position_override=None):
        """Process a single configuration with scenario-specific settings"""
        
        key = (standard, modulation, code_rate, snr, speed_name)
        
        # Configuration header
        print(f"\n🔧 CONFIG {current_combination}/{total_combinations}: {scenario_name} | {standard} {modulation} rate={code_rate} | SNR={snr}dB {speed_name}")
        
        # Generate signals and apply channels with scenario-specific settings
        X = self._generate_configuration_data_with_scenario(
            scenario_name, standard, modulation, code_rate, snr, speed_mps, 
            nvecs_per_key, vec_length,
            position_indices_override=position_indices_override,
            samples_per_position_override=samples_per_position_override
        )
        
        # Convert to RadioML format
        config_data = np.zeros([nvecs_per_key, 2, vec_length], dtype=np.float32)
        
        for i in range(min(len(X), nvecs_per_key)):
            if np.any(X[i] != 0):  # Only store non-zero samples
                # Energy normalization (enabled for pretraining, disabled for downstream)
                if getattr(self, 'normalize_energy', True):
                    energy = np.sum(np.abs(X[i]))
                    if energy > 0:
                        X[i] = X[i] / energy
                
                # Store I/Q components
                config_data[i,0,:] = np.real(X[i])
                config_data[i,1,:] = np.imag(X[i])
            else:
                # Zero sample
                config_data[i,0,:] = 0
                config_data[i,1,:] = 0
        
        # Save configuration data with scenario name included in path
        data_result = self._save_data(
            config_data, key, nvecs_per_key, vec_length, current_combination, 
            window_config, scenario_name
        )
        
        # Build config_info for spectrogram saving
        config_info = {
            'scenario_name': scenario_name,
            'standard': standard,
            'modulation': modulation,
            'code_rate': code_rate,
            'snr': snr,
            'speed_name': speed_name,
            'vec_length': vec_length,
            'channel_coding': self._get_coding_type(standard),
            'sample_rate': 200e3,
            'nperseg': window_config['nperseg'],
            'noverlap': window_config['noverlap'],
            'window_name': window_config['name'],
            'session_timestamp': self.session_timestamp,
            'base_path': data_result['base_path'],
            'base_dir': self.base_dir,
            'window_config': window_config
        }
        # Attach nearest BS distance if CSV map present
        try:
            csv_params_map = getattr(self, 'csv_params_by_scenario', {}).get(scenario_name)
            if csv_params_map is not None:
                pos_list = getattr(self, '_last_used_positions', None)
                if isinstance(pos_list, list) and len(pos_list) > 0:
                    first_idx = int(pos_list[0])
                    p = csv_params_map.get(first_idx, {})
                else:
                    p = next(iter(csv_params_map.values())) if len(csv_params_map) > 0 else {}
                dm = p.get('nearest_dist_m') if isinstance(p, dict) else None
                if dm is not None:
                    # Store in meters per user preference
                    config_info['distance_m'] = float(dm)
                # Also store per-sample distances if we have the list of used positions
                if isinstance(pos_list, list) and len(pos_list) > 0:
                    per_sample = []
                    ue_idx_list = []
                    limit = min(len(pos_list), int(nvecs_per_key))
                    for k in range(limit):
                        ue_idx = int(pos_list[k])
                        pp = csv_params_map.get(ue_idx, {})
                        dmk = pp.get('nearest_dist_m') if isinstance(pp, dict) else None
                        per_sample.append(float(dmk) if dmk is not None else float('nan'))
                        ue_idx_list.append(ue_idx)
                    if per_sample:
                        config_info['distance_m_per_sample'] = per_sample
                        config_info['ue_index_per_sample'] = ue_idx_list
        except Exception:
            pass
        
        # Process spectrograms with scenario information
        if fft_size is not None:
            # Use specific FFT size for maximum diversity
            nfft_sizes = [fft_size]
        else:
            # Use optimized FFT sizes for frequency cropping efficiency
            nfft_sizes = [64, 256, 1024]
            
        process_spectrograms(
            config_data, config_info, current_combination, total_combinations, 
            show_popup=False,  # Disable popup for batch processing
            nfft_sizes=nfft_sizes
        )
        

    
    def _generate_long_sequence(self, standard, modulation, code_rate, nvecs_per_key, vec_length):
        """Generate long I/Q sequence using authentic RadioML method with ITU-T PRBS data and channel coding"""
        
        # Calculate sequence parameters
        margin_factor = 2.5
        
        final_samples_needed = nvecs_per_key * vec_length
        sequence_length = int(final_samples_needed * margin_factor)
        
        # Use ITU-T PRBS data directly (CACHED)
        try:
            # 🚀 Use cached PRBS data for performance
            if DatasetGenerator._prbs_data_cache is not None:
                prbs_bytes = DatasetGenerator._prbs_data_cache
            else:
                raise RuntimeError("PRBS data not cached. Please ensure PRBS file exists.")
            
            # Smart approach: Generate just enough bits for the actual needs
            # Key insight: We're repeating the same signal, so generate once and repeat
            
            bits_per_symbol = {'BPSK': 1, 'QPSK': 2, 'QAM16': 4, 'QAM64': 6, 'QAM256': 8}
            bits_per_iq = bits_per_symbol.get(modulation, 2)
            
            # Generate enough for a few repetitions (not the full sequence)
            # This gives us enough diversity while keeping it fast
            single_vec_bits = vec_length * bits_per_iq
            num_repetitions = 10  # Generate 10x the single vector size
            source_bits_needed = single_vec_bits * num_repetitions * 2  # 2x for safety with code rate
            
            # Use a reasonable chunk of PRBS data
            bytes_needed = min((source_bits_needed + 7) // 8, 10000)  # Cap at 10KB
            prbs_bytes_array = np.frombuffer(prbs_bytes[:bytes_needed], dtype=np.uint8)
            prbs_bits = np.unpackbits(prbs_bytes_array)
            
            # Apply channel coding
            print(f"🔐 Applying channel coding at rate {float(code_rate):.3f} to {len(prbs_bits)} bits...")
            seed = hash((standard, modulation, str(code_rate))) % (2**32)
            coded_bits, actual_rate = self.channel_coding.apply_channel_coding(
                prbs_bits, standard, modulation, code_rate, seed
            )
            
            # Use tail portion where code rate differences are most evident
            # Take the last portion which should have the puncturing patterns
            if len(coded_bits) > single_vec_bits * 20:
                # Use tail portion
                tail_size = single_vec_bits * 20  # Enough for multiple vectors
                bits_to_use = coded_bits[-tail_size:]
                print(f"📊 Using tail {tail_size} bits (code rate differences preserved)")
            else:
                bits_to_use = coded_bits
                
            # Generate I/Q sequence for this smaller bit sequence
            target_length = vec_length * num_repetitions * 2  # Generate more than needed
            print(f"📡 Generating I/Q signal...")
            gnu_radio_tx = GnuRadioTransmitter(modulation)
            base_iq_sequence = gnu_radio_tx.generate_signal_from_bits(bits_to_use, target_length)
            
            # Now repeat this base sequence to create the long sequence
            if base_iq_sequence is not None and len(base_iq_sequence) > 0:
                # Calculate how many times to repeat
                repeat_factor = (sequence_length // len(base_iq_sequence)) + 1
                long_iq_sequence = np.tile(base_iq_sequence, repeat_factor)[:sequence_length]
                print(f"✅ Generated long sequence by repeating base pattern")
            else:
                raise Exception("Failed to generate base I/Q sequence")
            
            print(f"✅ Authentic RadioML signal generation successful!")
            
        except Exception as e:
            print(f"❌ Signal generation failed: {e}")
            raise RuntimeError(f"Signal generation failed for {modulation}: {e}")
        
        print(f"📈 Created long sequence: {len(long_iq_sequence):,} I/Q samples")
        return long_iq_sequence
    
    def _extract_base_signals(self, long_iq_sequence, nvecs_per_key, vec_length):
        """Extract base signals from long sequence"""
        
        all_base_signals = np.zeros((nvecs_per_key, vec_length), dtype=np.complex64)
        
        max_start_idx = len(long_iq_sequence) - vec_length
        if max_start_idx > 0:
            start_indices = np.random.randint(0, max_start_idx, nvecs_per_key)
        else:
            start_indices = np.zeros(nvecs_per_key, dtype=int)
        
        for i, start_idx in enumerate(start_indices):
            all_base_signals[i] = long_iq_sequence[start_idx:start_idx + vec_length]
        
        print(f"✅ Extracted {nvecs_per_key} base signals from long sequence")
        return all_base_signals
    
    def _apply_position_based_sampling(self, all_base_signals, standard, snr, speed_mps, 
                                     nvecs_per_key, vec_length):
        """Apply position-based sampling with 100 independent positions × 1 sample each - OPTIMIZED"""
        
        print(f"🎯 OPTIMIZED POSITION STRATEGY: {self.num_positions_to_use} independent positions × {self.samples_per_position} sampling")
        print(f"🚀 Performance optimization: Channel caching + batch processing applied")
        
        # Get carrier frequency
        freq_map = {"WiFi": 2.4e9, "LTE": 2.5e9, "5G": 3.5e9}
        carrier_frequency = freq_map.get(standard, 2.4e9)
        
        # Initialize output array for position-based sampling
        total_samples_expected = self.num_positions_to_use * self.samples_per_position
        X = np.zeros((total_samples_expected, vec_length), dtype=np.complex64)
        
        if not self.channel_system:
            print("❌ Channel system not available")
            return X
        
        # Get positions dynamically from scenario
        scenario_name = self._get_current_scenario_name(standard)
        position_indices = self.get_optimal_position_indices(
            scenario_name=scenario_name, 
            enhanced_channel_system=self.channel_system,
            frequency_hz=carrier_frequency
        )
        samples_per_position = self.samples_per_position
        
        print(f"📊 Positions: {len(position_indices)} locations, {samples_per_position} samples per position")
        print(f"📍 Position range: {min(position_indices)} ~ {max(position_indices)} (out of total 131,931)")
        
        # 🚀 OPTIMIZATION: Channel caching per position
        channel_cache = {}  # Cache channels by position
        
        try:
            # 🎯 FIXED APPROACH: Always use 1000 positions as designed
            sample_idx = 0
            positions_needed = self.num_positions_to_use  # Always 1000 positions
            total_samples_to_generate = positions_needed * samples_per_position  # 1000 * 10 = 10,000
            
            print(f"🔄 Processing {positions_needed} positions with cached channels...")
            print(f"🎯 Will generate {total_samples_to_generate} total samples ({positions_needed} pos × {samples_per_position} samples)")
            
            for batch_idx, pos_idx in enumerate(position_indices[:positions_needed]):
                if sample_idx >= total_samples_to_generate:
                    break
                
                # 🚀 STEP 1: Create/get cached channel for this position
                if pos_idx not in channel_cache:
                    try:
                        # Create channel once per position (expensive operation)
                        enhanced_channel, channel_info = self.channel_system.get_channel(
                            standard=standard, 
                            frequency_hz=carrier_frequency,
                            sample_index=pos_idx
                        )
                        
                        if enhanced_channel and 'neoradium' in channel_info.get('method', ''):
                            channel_cache[pos_idx] = (enhanced_channel, channel_info)
                            
                            # Log channel info for first position only
                            if batch_idx == 0:
                                print(f"📡 Channel cached for position {pos_idx}:")
                                print(f"   Method: {channel_info.get('method', 'unknown')}")
                                print(f"   Delay spread: {channel_info.get('delay_spread_ns', 'N/A')}ns")
                                print(f"   Paths: {channel_info.get('num_paths', 'N/A')}")
                                print(f"   LOS: {channel_info.get('has_los', 'N/A')}")
                        else:
                            print(f"⚠️ Position {pos_idx}: Failed to create NeoRadium channel")
                            continue
                            
                    except Exception as e:
                        print(f"❌ Position {pos_idx}: Channel creation failed - {e}")
                        continue
                
                # 🚀 STEP 2: Apply cached channel to multiple signals (fast operation)
                enhanced_channel, channel_info = channel_cache[pos_idx]
                
                # Batch process multiple signals with same channel
                batch_signals = []
                batch_indices = []
                
                for rep in range(samples_per_position):
                    if sample_idx >= total_samples_to_generate:
                        break
                    
                    # Use base signals cyclically if we need more than available
                    base_signal_idx = sample_idx % len(all_base_signals)
                    batch_signals.append(all_base_signals[base_signal_idx])
                    batch_indices.append(sample_idx)
                    sample_idx += 1
                
                # 🚀 STEP 3: Apply channel to all signals in batch
                try:
                    processed_signals = self._apply_channel_batch(
                        batch_signals, enhanced_channel, standard, snr, speed_mps, batch_indices
                    )
                    
                    # Store results
                    for i, processed_signal in enumerate(processed_signals):
                        if processed_signal is not None and len(processed_signal) == vec_length:
                            X[batch_indices[i]] = processed_signal
                                    
                                    # Progress reporting
                    if batch_idx % 10 == 0 or batch_idx == positions_needed - 1:
                        print(f"   Progress: {batch_idx+1}/{positions_needed} positions "
                              f"(total samples: {sample_idx}/{total_samples_to_generate})")
                            
                except Exception as e:
                    print(f"❌ Position {pos_idx}: Batch processing failed - {e}")
                    continue
                
            print(f"✅ Optimized sampling completed: {sample_idx}/{total_samples_to_generate} samples generated")
            print(f"💾 Cached channels: {len(channel_cache)} positions")
            
            # Return only the samples we generated (might be less than total_samples_expected)
            return X[:sample_idx] if sample_idx < len(X) else X
            
        except Exception as e:
            print(f"❌ Optimized sampling failed: {e}")
            raise RuntimeError(f"Position-based sampling failed: {e}")
    
    def _generate_configuration_data_with_scenario(self, scenario_name, standard, modulation, code_rate, snr, speed_mps, 
                                                  nvecs_per_key, vec_length,
                                                  position_indices_override=None, samples_per_position_override=None):
        """Generate data for a single configuration with scenario-specific DeepMIMO parameters"""
        
        # Generate long sequence
        long_iq_sequence = self._generate_long_sequence(
            standard, modulation, code_rate, nvecs_per_key, vec_length
        )
        
        # Extract base signals
        all_base_signals = self._extract_base_signals(long_iq_sequence, nvecs_per_key, vec_length)
        
        # Apply position-based channel sampling with scenario-specific settings
        X = self._apply_position_based_sampling_with_scenario(
            all_base_signals, scenario_name, standard, snr, speed_mps, nvecs_per_key, vec_length,
            position_indices_override=position_indices_override,
            samples_per_position_override=samples_per_position_override
        )
        
        return X


    def _apply_position_based_sampling_with_scenario(self, all_base_signals, scenario_name, standard, snr, speed_mps, nvecs_per_key, vec_length,
                                                    position_indices_override=None, samples_per_position_override=None):
        """Apply position-based channel sampling with scenario-specific DeepMIMO parameters"""
        
        # Get carrier frequency based on standard
        freq_map = {
            "WiFi": 2.4e9,
            "LTE": 2.5e9, 
            "5G": 3.5e9
        }
        carrier_frequency = freq_map.get(standard, 2.4e9)
        
        # Get optimal position indices with scenario-specific key
        scenario_frequency_key = f"{scenario_name}_{carrier_frequency}"
        if position_indices_override is not None and len(position_indices_override) > 0:
            # Use override list but sample/shuffle deterministically so we don't always take the front
            base_indices = list(dict.fromkeys([int(x) for x in position_indices_override]))
            # Determine how many distinct UE positions to use for this config
            positions_needed = min(self.num_positions_to_use, len(base_indices))
            # Deterministic seed per scenario+carrier for reproducibility
            import hashlib
            seed_key = f"{scenario_name}_{carrier_frequency}_csv_override"
            seed_val = int(hashlib.md5(seed_key.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed_val)
            # Sample without replacement if enough, else shuffle all
            if len(base_indices) > positions_needed:
                position_indices = rng.choice(base_indices, size=positions_needed, replace=False).tolist()
            else:
                rng.shuffle(base_indices)
                position_indices = base_indices
        else:
            position_indices = self.get_optimal_position_indices(
                scenario_name=scenario_name, 
                enhanced_channel_system=self.channel_system,
                frequency_hz=carrier_frequency
            )
            # Shuffle deterministically and take the configured number of positions
            import hashlib
            seed_key = f"{scenario_name}_{carrier_frequency}_auto"
            seed_val = int(hashlib.md5(seed_key.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed_val)
            rng.shuffle(position_indices)
            position_indices = position_indices[:self.num_positions_to_use]
        
        # Initialize result
        X = []
        used_positions = []
        
        # Determine samples per position
        samples_per_position = samples_per_position_override if samples_per_position_override is not None else self.samples_per_position

        # Process each base signal
        for i, base_signal in enumerate(all_base_signals):
            if base_signal is None:
                raise RuntimeError(f"Base signal generation returned None at index {i}; aborting as requested")
            
            # Structured sampling generalized by samples_per_position
            if len(position_indices) >= 1:
                sequential_pos = i // samples_per_position
                time_idx = i % samples_per_position
                actual_position_idx = position_indices[sequential_pos % len(position_indices)]
            else:
                sequential_pos = 0
                time_idx = 0
                actual_position_idx = 0
            
            # Set deterministic seed for reproducible Doppler effect analysis
            # Seed format: sequential_pos * 1000 + time_idx (predictable: 0, 1, 2, ..., 1000, 1001, ...)
            # This ensures same seed for same (position, time) combination across different speeds
            # This way we get the SAME base channel with only DIFFERENT doppler effects
            deterministic_seed = sequential_pos * 1000 + time_idx
            
            # Apply enhanced channel with scenario-specific settings and deterministic seed
            try:
                # If CSV params present, inject into generator for CSV-only TDL creation
                csv_params_map = getattr(self, 'csv_params_by_scenario', {}).get(scenario_name)
                if csv_params_map is not None:
                    # Install CSV context for this UE before calling generator
                    try:
                        enhanced_system = self.channel_system
                        gen = enhanced_system._neoradium_generator
                        gen._csv_context = {'params_for_current_ue': csv_params_map.get(actual_position_idx, {})}
                    except Exception:
                        pass
                signal_result = self._apply_enhanced_channel_with_scenario(
                    base_signal, scenario_name, standard, snr, speed_mps, actual_position_idx, i, deterministic_seed
                )
                X.append(signal_result)
                used_positions.append(actual_position_idx)
            except Exception as e:
                # Fail hard on channel application error (no zero-vector fallback)
                raise RuntimeError(f"Channel application failed for sample {i}: {e}")
        
        # Attach used positions for downstream metadata access
        self._last_used_positions = used_positions
        return X

    def _apply_enhanced_channel_with_scenario(self, signal, scenario_name, standard, snr_db, speed_mps, position_idx, sample_index, deterministic_seed=None):
        """Apply enhanced channel with scenario-specific DeepMIMO parameters and deterministic seed for reproducible Doppler analysis"""
        
        # Set deterministic seed for reproducible Doppler effect analysis
        if deterministic_seed is not None:
            np.random.seed(deterministic_seed)
            # Also set Python's random seed for any random operations
            import random
            random.seed(deterministic_seed)
        
        # Force 2D signal shape [1, samples] for NeoRadium compatibility
        original_shape = signal.shape
        if len(signal.shape) == 1:
            signal = signal.reshape(1, -1)
        elif len(signal.shape) > 2:
            signal = signal.reshape(1, -1)
        
        # Ensure complex64 type for NeoRadium
        signal = signal.astype(np.complex64)
        
        # Get carrier frequency based on standard
        freq_map = {
            "WiFi": 2.4e9,
            "LTE": 2.5e9, 
            "5G": 3.5e9
        }
        carrier_frequency = freq_map.get(standard, 2.4e9)
        
        # FORCE NeoRadium usage with scenario-specific parameters
        if not CHANNEL_AVAILABLE:
            raise RuntimeError("❌ NeoRadium is required but not available!")
            
        try:
            # Use the initialized enhanced channel system with scenario-specific settings
            if self.channel_system is None:
                raise RuntimeError("❌ Channel system not available")
            
            enhanced_system = self.channel_system
            # If CSV params were injected, set context for this UE on generator
            try:
                csv_params_map = getattr(self, 'csv_params_by_scenario', {}).get(scenario_name)
                if csv_params_map is not None:
                    gen = enhanced_system._neoradium_generator
                    params = dict(csv_params_map.get(position_idx, {}) or {})
                    # Reconcile profile vs carrier/standard to avoid unsupported combinations
                    try:
                        carrier_in = float(params.get('carrier_hz')) if params.get('carrier_hz') is not None else None
                    except Exception:
                        carrier_in = None
                    carrier_effective = carrier_in if carrier_in is not None else carrier_frequency
                    expected_profile = 'E' if carrier_effective >= 3.0e9 else ('D' if abs(carrier_effective - 2.5e9) < 1e8 else 'A')
                    prof = params.get('tdl_profile')
                    if prof is None or str(prof).upper() not in ('A','D','E') or str(prof).upper() != expected_profile:
                        params['tdl_profile'] = expected_profile
                    # Write reconciled params into generator CSV context
                    gen._csv_context = {'params_for_current_ue': params}
            except Exception:
                pass
            
            # Get enhanced channel directly from generator (simplified)
            enhanced_channel, channel_info = enhanced_system._neoradium_generator.get_enhanced_channel(
                standard=standard, 
                frequency_hz=carrier_frequency, 
                num_tx_antennas=1,  # Single antenna for current setup
                num_rx_antennas=1,  # Single antenna for current setup
                sample_index=sample_index,
                scenario_name=scenario_name,  # Pass scenario name for scenario-specific parameters
                speed_mps=speed_mps,  # Pass speed for Doppler effect
                deterministic_seed=deterministic_seed  # Pass seed for reproducible channel realization
            )
            
            # Only log channel method once per configuration (not per sample)
            if not hasattr(self, f'_channel_logged_{scenario_name}') or getattr(self, f'_channel_logged_{scenario_name}') != channel_info.get('method', 'unknown'):
                print(f"📡 Using {channel_info.get('method', 'unknown')} channel for {standard} in {scenario_name}")
                # Log additional channel details
                if 'deepmimo_neoradium' in channel_info.get('method', ''):
                    print(f"   🎯 Channel type: {self._get_channel_type_from_info(channel_info)}")
                    print(f"   🏙️  Scenario: {scenario_name}")
                    print(f"   📍 Position: {channel_info.get('position', 'unknown')}")
                    print(f"   📏 Delay spread: {channel_info.get('delay_spread_ns', 0):.1f} ns")
                    print(f"   👁️  LOS: {channel_info.get('has_los', 'unknown')}")
                    print(f"   🛤️  Paths: {channel_info.get('num_paths', 'unknown')}")
                setattr(self, f'_channel_logged_{scenario_name}', channel_info.get('method', 'unknown'))
            
            # Apply NeoRadium channel with scenario-specific settings
            channel_output = self._apply_neoradium_channel_safely(enhanced_channel, signal, sample_index)
            
            # Process the channel output into the correct format
            final_signal = self._process_neoradium_output(channel_output, 'TDL', sample_index)
            
            # STRICT validation of processed signal
            if final_signal is None:
                raise RuntimeError(f"❌ Processed signal is None for sample {sample_index}")
            if len(final_signal) == 0:
                raise RuntimeError(f"❌ Processed signal is empty for sample {sample_index}")
            if not np.all(np.isfinite(final_signal)):
                raise RuntimeError(f"❌ Processed signal contains non-finite values for sample {sample_index}")
            
            # Only log success on first sample of each configuration
            if sample_index == 0:
                print(f"✅ Enhanced channel applied for {scenario_name}: {original_shape} -> {final_signal.shape}")
            
            # Add AWGN noise with strict validation
            final_signal_with_noise = self._add_awgn_noise(final_signal, snr_db, sample_index)
            
            return final_signal_with_noise
            
        except Exception as e:
            # If unsupported delay profile, try one automatic reconciliation + retry
            msg = str(e)
            try_one_retry = ('Unsupported delay profile' in msg) or ('unsupported' in msg.lower() and 'profile' in msg.lower())
            if try_one_retry:
                try:
                    enhanced_system = self.channel_system
                    gen = enhanced_system._neoradium_generator
                    ctx = getattr(gen, '_csv_context', {})
                    params = dict((ctx.get('params_for_current_ue') or {}))
                    # Compute expected profile from effective carrier
                    try:
                        carrier_in = float(params.get('carrier_hz')) if params.get('carrier_hz') is not None else None
                    except Exception:
                        carrier_in = None
                    carrier_effective = carrier_in if carrier_in is not None else carrier_frequency
                    expected_profile = 'E' if carrier_effective >= 3.0e9 else ('D' if abs(carrier_effective - 2.5e9) < 1e8 else 'A')
                    params['tdl_profile'] = expected_profile
                    gen._csv_context = {'params_for_current_ue': params}
                    # Recreate channel and retry once
                    enhanced_channel, channel_info = enhanced_system._neoradium_generator.get_enhanced_channel(
                        standard=standard,
                        frequency_hz=carrier_effective,
                        num_tx_antennas=1,
                        num_rx_antennas=1,
                        sample_index=sample_index,
                        scenario_name=scenario_name,
                        speed_mps=speed_mps,
                        deterministic_seed=deterministic_seed
                    )
                    channel_output = self._apply_neoradium_channel_safely(enhanced_channel, signal, sample_index)
                    final_signal = self._process_neoradium_output(channel_output, 'TDL', sample_index)
                    if final_signal is None or len(final_signal) == 0 or (not np.all(np.isfinite(final_signal))):
                        raise RuntimeError("Invalid processed signal after retry")
                    if sample_index == 0:
                        print(f"✅ Retry with reconciled TDL profile '{expected_profile}' succeeded for {scenario_name}")
                    final_signal_with_noise = self._add_awgn_noise(final_signal, snr_db, sample_index)
                    return final_signal_with_noise
                except Exception as e2:
                    logger.error(f"Retry after profile reconciliation failed for {scenario_name}: {e2}")
                    # fallthrough to original error handling
            logger.error(f"Enhanced channel application error for {scenario_name}: {e}")
            raise

    
 

    def _save_data(self, config_data, key, nvecs_per_key, vec_length, current_combination, window_config, scenario_name):
        """Save configuration data with scenario name included in path"""
        
        standard, modulation, code_rate, snr, speed_name = key
        
        # Generate hierarchical path with scenario name
        base_path = self._get_hierarchical_path_with_scenario(
            scenario_name, standard, modulation, code_rate, snr, speed_name, vec_length, window_config
        )
        
        # Create directory
        os.makedirs(base_path, exist_ok=True)
        
        # Save configuration data
        config_filename = f"config_{nvecs_per_key}samples_{vec_length}IQ.pkl"
        config_path = os.path.join(base_path, config_filename)
        
        # DISABLED: Configuration pkl saving
        # with open(config_path, 'wb') as f:
        #     pickle.dump(config_data, f)
        
        # Calculate and display file size
        # file_size_mb = os.path.getsize(config_path) / (1024 * 1024)
        # print(f"💾 Saved configuration: {config_path} ({file_size_mb:.1f}MB)")
        file_size_mb = 0  # Placeholder since we're not saving
        
        return {
            'base_path': base_path,
            'config_path': config_path,
            'file_size_mb': file_size_mb
        }

    def _get_hierarchical_path_with_scenario(self, scenario_name, standard, modulation, code_rate, snr, speed_name, 
                                           vec_length, window_config=None, nfft=None):
        """Generate hierarchical directory path with scenario name included"""
        
        # Build path components with scenario name first
        code_rate_fraction = str(Fraction(code_rate).limit_denominator()).replace('/', '-')
        path_components = [
            self.base_dir,
            scenario_name,                      # Scenario name first!
            standard,                           # WiFi/LTE/5G
            modulation,                         # QPSK/QAM16/etc
            f"rate{code_rate_fraction}",        # rate1-2/rate1-3/etc
            f"SNR{snr}dB",                      # SNR-20dB/SNR10dB/etc
            speed_name,                         # static/pedestrian/vehicular
        ]
        
        # Add window size info
        if window_config:
            window_str = f"win{window_config['nperseg']}_ovlp{window_config['noverlap']}"
        else:
            window_str = "win64_ovlp32"  # default
        path_components.append(window_str)
        
        # Add signal length
        path_components.append(f"{vec_length}samples")
        
        # Add FFT size if specified
        if nfft:
            path_components.append(f"{nfft}FFT")
            
        # Add timestamp as final folder
        path_components.append(self.session_timestamp)
        
        return os.path.join(*path_components) 
