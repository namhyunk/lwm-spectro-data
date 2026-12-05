#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced DeepMIMO + NeoRadium Integration for Realistic Channel Modeling
Combines DeepMIMO ray-tracing datasets with NeoRadium advanced channel modeling
"""

import numpy as np
import os
import pickle
from typing import Dict, Optional, Tuple, List, Any, Union
from dataclasses import dataclass
import logging
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# Reduce logging noise for this module  
logger.setLevel(logging.WARNING)

# Import order: Try NeoRadium first, then fallback to Sionna
NEORADIUM_AVAILABLE = False
try:
    from neoradium import TdlChannel
    NEORADIUM_AVAILABLE = True
    logger.info("✅ NeoRadium available - Using TDL channel modeling")
except ImportError:
    logger.warning("⚠️ NeoRadium not available - Will fallback to Sionna")

# Sionna imports
try:
    # Try the correct import path for Sionna 1.1.0
    from sionna.phy.channel.tr38901 import TDL, CDL, AntennaArray
    import tensorflow as tf
    SIONNA_AVAILABLE = True
    logger.info("✅ Sionna available for fallback")
except ImportError:
    try:
        # Try alternative import path for older versions
        import sionna.phy.channel.tr38901 as sn_tr38901
        from sionna.phy.channel.tr38901 import TDL, CDL, AntennaArray
        import tensorflow as tf
        SIONNA_AVAILABLE = True
        logger.info("✅ Sionna available for fallback (alt import)")
    except ImportError:
        logger.warning("⚠️ Sionna not available - Cannot create fallback channels")
        SIONNA_AVAILABLE = False

# DeepMIMO imports
try:
    import deepmimo
    DEEPMIMO_AVAILABLE = True
    logger.info("✅ DeepMIMO v4 available")
except ImportError:
    logger.error("❌ DeepMIMO not available")
    DEEPMIMO_AVAILABLE = False

@dataclass
class ChannelSample:
    """DeepMIMO channel sample with computed properties"""
    position: Tuple[float, float, float]  # (x, y, z) coordinates
    path_delays: np.ndarray              # Path delays in seconds
    path_powers: np.ndarray              # Path powers in dB
    aoa_phi: np.ndarray                  # Azimuth angles of arrival (degrees)
    aoa_theta: np.ndarray                # Elevation angles of arrival (degrees)  
    aod_phi: np.ndarray                  # Azimuth angles of departure (degrees)
    aod_theta: np.ndarray                # Elevation angles of departure (degrees)
    phases: np.ndarray                   # Path phases in radians
    bounce_positions: Optional[np.ndarray] = None  # Scattering point positions
    scenario: Optional[str] = None                 # Originating DeepMIMO scenario
    
    @property
    def delay_spread_ns(self) -> float:
        """RMS delay spread in nanoseconds"""
        if len(self.path_delays) <= 1:
            return 0.0
        
        # Convert to nanoseconds
        delays_ns = self.path_delays * 1e9
        powers_linear = 10**(self.path_powers / 10)
        
        # Check for zero total power
        total_power = np.sum(powers_linear)
        if total_power <= 0:
            return 0.0
        
        # RMS delay spread
        mean_delay = np.sum(delays_ns * powers_linear) / total_power
        variance = np.sum(powers_linear * (delays_ns - mean_delay)**2) / total_power
        
        # Ensure variance is non-negative (numerical stability)
        if variance <= 0:
            return 0.0
            
        rms_delay = np.sqrt(variance)
        return float(rms_delay)
    
    @property 
    def has_los(self) -> bool:
        """Check if Line-of-Sight component exists (first tap much stronger)"""
        if len(self.path_powers) < 2:
            return True
        return (self.path_powers[0] - self.path_powers[1]) > 6.0  # 6dB threshold
    
    @property
    def k_factor_db(self) -> Optional[float]:
        """Rician K-factor in dB (LOS/NLOS power ratio)"""
        if not self.has_los or len(self.path_powers) < 2:
            return None
        
        try:
            los_power = 10**(self.path_powers[0] / 10)
            nlos_power = np.sum(10**(self.path_powers[1:] / 10))
            
            # Check for valid power values
            if los_power <= 0 or nlos_power <= 0:
                return None
                
            k_factor = 10 * np.log10(los_power / nlos_power)
            
            # Sanity check: K-factor should be reasonable
            if np.isfinite(k_factor) and -20 <= k_factor <= 30:  # Reasonable range
                return float(k_factor)
            else:
                return None
                
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
    
    @property
    def angle_spreads(self) -> Dict[str, float]:
        """Calculate angle spreads from DeepMIMO data"""
        spreads = {}
        
        # Valid data mask
        valid_mask = ~(np.isnan(self.aoa_phi) | np.isnan(self.aod_phi) | 
                      np.isnan(self.aoa_theta) | np.isnan(self.aod_theta))
        
        if np.any(valid_mask):
            # Calculate RMS angle spreads in radians
            spreads['aoa_azimuth'] = float(np.std(np.radians(self.aoa_phi[valid_mask])))
            spreads['aod_azimuth'] = float(np.std(np.radians(self.aod_phi[valid_mask])))
            spreads['aoa_elevation'] = float(np.std(np.radians(self.aoa_theta[valid_mask])))
            spreads['aod_elevation'] = float(np.std(np.radians(self.aod_theta[valid_mask])))
        else:
            # Fallback values
            spreads = {
                'aoa_azimuth': 0.1,  # ~5.7 degrees
                'aod_azimuth': 0.1,
                'aoa_elevation': 0.1,
                'aod_elevation': 0.1
            }
            
        return spreads

class DeepMIMOChannelExtractor:
    """Extracts channel parameters from DeepMIMO scenarios"""
    
    # No fixed scenario mapping - each scenario represents unique environment
    
    def __init__(self, cache_dir: str = None):
        if not DEEPMIMO_AVAILABLE:
            raise ImportError("DeepMIMO not available")
        # This module is also imported top-level (pickled ChannelSample), so no relative import of core.paths.
        if cache_dir is None:
            cache_dir = os.environ.get("LS_DEEPMIMO_CACHE_DIR", "./deepmimo_cache")
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.datasets = {}  # Cache loaded datasets
        

    
    def load_scenario(self, frequency_hz: float, scenario_name: str) -> Any:
        """Load DeepMIMO scenario - SKIP IF SAMPLES CACHED"""
        if not scenario_name:
            raise ValueError(f"❌ Scenario name is required")
        
        logger.info(f"🎯 Loading scenario: {scenario_name} for {frequency_hz/1e9:.1f}GHz")
        
        # Check memory cache first
        if scenario_name in self.datasets:
            logger.info(f"✅ Using cached scenario: {scenario_name}")
            return self.datasets[scenario_name]
        
        # If we already have cached samples, don't reload the full scenario
        # Check for multiple possible cache file patterns
        cache_patterns = [
            f"{scenario_name}_samples.pkl",
            f"{scenario_name}_3p5_samples.pkl", 
            f"{scenario_name}_{int(frequency_hz)}_samples.pkl"
        ]
        
        samples_cache_file = None
        for pattern in cache_patterns:
            candidate_file = os.path.join(self.cache_dir, pattern)
            if os.path.exists(candidate_file) and os.path.getsize(candidate_file) > 0:
                samples_cache_file = candidate_file
                logger.info(f"📁 Valid samples cache found: {pattern}, skipping DeepMIMO loading entirely")
                return None
            elif os.path.exists(candidate_file):
                logger.warning(f"⚠️ Found empty cache file: {pattern}, removing it")
                os.remove(candidate_file)
        
        logger.info(f"🔄 Loading and computing DeepMIMO scenario: {scenario_name}")
        logger.warning(f"⚠️ This will process {scenario_name} with ~130k UE positions - will take time!")
        
        try:
            # Load dataset - DeepMIMO will handle path automatically
            dataset = deepmimo.load(scenario_name)
            
            # Compute channels (this is the slow part)
            logger.info("Computing channels... (this will take several minutes)")
            dataset.compute_channels()
            
            # Cache in memory only (avoid pickle issues with complex objects)
            self.datasets[scenario_name] = dataset
            logger.info(f"✅ Scenario {scenario_name} loaded and cached in memory")
            
            return dataset
            
        except Exception as e:
            logger.error(f"Failed to load scenario {scenario_name}: {e}")
            raise
    
    def sample_channels(self, frequency_hz: float, num_samples: int = 100, seed: Optional[int] = None, scenario_name: str = None, standard: Optional[str] = None) -> List[ChannelSample]:
        """Sample channels from DeepMIMO scenario with deterministic sampling for consistency"""
        if not scenario_name:
            raise ValueError(f"❌ Scenario name is required")
            
        logger.info(f"🎯 Sampling {num_samples} channels from scenario: {scenario_name} for {frequency_hz/1e9:.1f}GHz")
        
        # Set deterministic seed for consistent sampling across configurations
        if seed is not None:
            # If specific seed provided, use it directly
            np.random.seed(seed)
        else:
            # Use hash of scenario+frequency for deterministic but different seeds per scenario
            # BUG FIX: Previously used only frequency_hz for hash, causing different scenarios with same frequency
            # to select identical UE positions (e.g., all 5G scenarios selected same UE positions)
            import hashlib
            scenario_freq_key = f"{scenario_name}_{frequency_hz}"
            hash_val = int(hashlib.md5(scenario_freq_key.encode()).hexdigest()[:8], 16)
            np.random.seed(hash_val)

        # Preferred ultra-compact cache: per-scenario only
        selected100_file_scenario = os.path.join(self.cache_dir, f"{scenario_name}_selected100.pkl")
        # Backward-compatible alternatives
        selected100_file_std = os.path.join(self.cache_dir, f"{scenario_name}_{standard.lower()}_selected100.pkl") if standard else None
        selected100_file_legacy = os.path.join(self.cache_dir, f"{scenario_name}_{int(frequency_hz)}_selected100.pkl")

        for selected100_file in [p for p in [selected100_file_scenario, selected100_file_std, selected100_file_legacy] if p]:
            if os.path.exists(selected100_file) and os.path.getsize(selected100_file) > 0:
                logger.debug(f"📁 Loading selected-100 cache: {selected100_file}")
                try:
                    with open(selected100_file, 'rb') as f:
                        selected_payload = pickle.load(f)
                    # Support either raw list or a dict with 'samples'
                    if isinstance(selected_payload, dict) and 'samples' in selected_payload:
                        selected_samples = selected_payload['samples']
                    else:
                        selected_samples = selected_payload

                    if not isinstance(selected_samples, list) or len(selected_samples) == 0:
                        raise ValueError("Selected-100 cache contains no samples")

                    # Return requested count deterministically (preserve saved order)
                    if len(selected_samples) >= num_samples:
                        return selected_samples[:num_samples]
                    else:
                        return selected_samples
                except Exception as e:
                    raise RuntimeError(f"Failed to load selected-100 cache: {e}. Cache may be corrupted.")
        
        # Check if we have pre-extracted samples cached - try multiple patterns
        cache_patterns = [
            f"{scenario_name}_samples.pkl",
            f"{scenario_name}_3p5_samples.pkl",
            f"{scenario_name}_{int(frequency_hz)}_samples.pkl"
        ]
        
        samples_cache_file = None
        for pattern in cache_patterns:
            candidate_file = os.path.join(self.cache_dir, pattern)
            if os.path.exists(candidate_file) and os.path.getsize(candidate_file) > 0:
                samples_cache_file = candidate_file
                logger.debug(f"📁 Loading pre-extracted samples from cache: {pattern}")
                break
                
        if samples_cache_file:
            try:
                with open(samples_cache_file, 'rb') as f:
                    all_samples = pickle.load(f)
                # Return deterministic subset instead of random
                if len(all_samples) >= num_samples:
                    # Use deterministic selection based on scenario+frequency hash
                    # BUG FIX: Previously used only frequency_hz for hash, causing different scenarios with same frequency
                    # to select identical samples from cache (e.g., all 5G scenarios selected same cached samples)
                    import hashlib
                    scenario_freq_key = f"{scenario_name}_{frequency_hz}"
                    hash_val = int(hashlib.md5(scenario_freq_key.encode()).hexdigest()[:8], 16)
                    np.random.seed(hash_val)
                    selected_indices = np.random.choice(len(all_samples), num_samples, replace=False)
                    selected_samples = [all_samples[i] for i in selected_indices]
                    logger.debug(f"✅ Using {len(selected_samples)} cached samples (deterministic selection for {scenario_name})")
                    return selected_samples
                else:
                    logger.debug(f"✅ Using all {len(all_samples)} cached samples")
                    return all_samples
            except Exception as e:
                logger.warning(f"Failed to load samples cache: {e}, recomputing...")
                # Remove corrupted cache file
                try:
                    os.remove(samples_cache_file)
                    logger.info("🗑️ Removed corrupted cache file")
                except:
                    pass
        
        # Load scenario (this uses channel caching)
        dataset = self.load_scenario(frequency_hz, scenario_name)
        
        # If dataset is None, it means we should skip processing (samples already cached)
        if dataset is None:
            logger.error("Dataset is None and no cached samples found")
            raise ValueError("No valid channel samples available")
        
        # Get number of UEs from dataset
        n_ue = dataset.n_ue if hasattr(dataset, 'n_ue') else len(dataset.ch)
        logger.debug(f"🔍 Found {n_ue} UE positions")
        
        # Deterministic sampling: use scenario+frequency seed (already set above) for consistent UE selection
        max_check = min(num_samples * 10, n_ue)  # Check 10x desired samples or all UEs
        
        # Create deterministic UE indices based on scenario+frequency (seed already set above)
        # BUG FIX: Don't reset seed here - use the scenario+frequency seed set earlier
        ue_indices = np.random.choice(n_ue, max_check, replace=False)
        
        logger.debug(f"📊 Extracting samples from {max_check} deterministic UEs (scenario: {scenario_name})...")
        all_samples = []
        
        for idx in ue_indices:
            try:
                # Extract channel parameters using DeepMIMO v4 API
                delays = dataset.delay[idx] if hasattr(dataset, 'delay') else np.array([])
                powers = dataset.power[idx] if hasattr(dataset, 'power') else np.array([])
                
                # Skip if no valid data
                if len(delays) == 0 or len(powers) == 0:
                    continue
                    
                # Check for NaN values and filter them out
                valid_mask = ~(np.isnan(delays) | np.isnan(powers))
                if not np.any(valid_mask):
                    continue
                    
                # Filter valid paths
                valid_delays = delays[valid_mask]
                valid_powers = powers[valid_mask]
                
                # 🎯 Filter samples with at least 2 paths as requested
                if len(valid_delays) < 2:
                    continue
                
                # Extract position (rx_pos for UE position in v4)
                try:
                    position = tuple(dataset.rx_pos[idx]) if hasattr(dataset, 'rx_pos') else (0, 0, 0)
                except (IndexError, TypeError):
                    position = (0, 0, 0)  # Fallback position
                
                # Extract angles (with fallbacks)
                try:
                    aoa_phi = dataset.aoa_az[idx][valid_mask] if hasattr(dataset, 'aoa_az') else np.zeros_like(valid_delays)
                    aoa_theta = dataset.aoa_el[idx][valid_mask] if hasattr(dataset, 'aoa_el') else np.zeros_like(valid_delays)
                    aod_phi = dataset.aod_az[idx][valid_mask] if hasattr(dataset, 'aod_az') else np.zeros_like(valid_delays)
                    aod_theta = dataset.aod_el[idx][valid_mask] if hasattr(dataset, 'aod_el') else np.zeros_like(valid_delays)
                except (IndexError, TypeError):
                    aoa_phi = np.zeros_like(valid_delays)
                    aoa_theta = np.zeros_like(valid_delays)
                    aod_phi = np.zeros_like(valid_delays)
                    aod_theta = np.zeros_like(valid_delays)
                
                # Extract phases (with fallbacks)
                try:
                    phases = dataset.phase[idx][valid_mask] if hasattr(dataset, 'phase') else np.random.uniform(0, 2*np.pi, len(valid_delays))
                except (IndexError, TypeError):
                    phases = np.random.uniform(0, 2*np.pi, len(valid_delays))
                
                # Extract bounce positions (optional)
                bounce_pos = None
                try:
                    if hasattr(dataset, 'bounce_pos'):
                        bounce_pos = dataset.bounce_pos[idx]
                        if np.any(np.isnan(bounce_pos)):
                            bounce_pos = None
                except (IndexError, TypeError):
                    bounce_pos = None
                
                # 🎯 RELAXED quality checks - accept more samples for better diversity
                if len(valid_delays) >= 1:
                    # Calculate delay spread (handle single path case)
                    delays_ns = valid_delays * 1e9
                    powers_linear = 10**(valid_powers / 10)
                    total_power = np.sum(powers_linear)
                    
                    if total_power > 0:
                        if len(valid_delays) == 1:
                            # Single path: delay spread = 0 (acceptable for LOS)
                            rms_delay_spread = 0.0
                        else:
                            # Multiple paths: calculate RMS delay spread
                            mean_delay = np.sum(delays_ns * powers_linear) / total_power
                            variance = np.sum(powers_linear * (delays_ns - mean_delay)**2) / total_power
                            rms_delay_spread = np.sqrt(max(0, variance))
                        
                        # 🎯 RELAXED: Accept wider range (0-2000 ns) to get more samples
                        if 0.0 <= rms_delay_spread <= 2000.0:
                            # Create sample
                            sample = ChannelSample(
                                position=position,
                                path_delays=valid_delays,
                                path_powers=valid_powers,
                                aoa_phi=aoa_phi,
                                aoa_theta=aoa_theta,
                                aod_phi=aod_phi,
                                aod_theta=aod_theta,
                                phases=phases,
                                bounce_positions=bounce_pos,
                                scenario=scenario_name,
                            )
                            
                            all_samples.append(sample)
                
            except Exception as e:
                logger.warning(f"Failed to process UE {idx}: {e}")
                continue
        
        if len(all_samples) == 0:
            raise ValueError("No valid channel samples found")
            
        # Cache the extracted samples
        logger.debug(f"💾 Caching {len(all_samples)} extracted samples...")
        try:
            with open(samples_cache_file, 'wb') as f:
                pickle.dump(all_samples, f)
            logger.debug("✅ Samples cached to disk")
        except Exception as e:
            logger.warning(f"Failed to cache samples: {e}")
        
        # Return requested number of samples deterministically
        if len(all_samples) >= num_samples:
            # Use deterministic selection based on frequency hash
            import hashlib
            hash_val = int(hashlib.md5(str(frequency_hz).encode()).hexdigest()[:8], 16)
            np.random.seed(hash_val)
            selected_indices = np.random.choice(len(all_samples), num_samples, replace=False)
            selected_samples = [all_samples[i] for i in selected_indices]
            logger.debug(f"✅ Extracted {len(selected_samples)} channel samples (deterministic)")
            return selected_samples
        else:
            logger.debug(f"✅ Extracted all {len(all_samples)} channel samples")
            return all_samples

class ChannelGenerator:
    """Generates CDL/TDL channels using DeepMIMO parameters"""
    
    def __init__(self):
        if not NEORADIUM_AVAILABLE:
            raise ImportError("NeoRadium not available")

    def get_enhanced_channel(self, standard: str, frequency_hz: float,
                           num_tx_antennas: int = 1, num_rx_antennas: int = 1,
                           sample_index: int = 0, scenario_name: str = None,
                           speed_mps: float = 0.0,
                           deterministic_seed: int = None):
        # CSV-only short-circuit: if caller provided pre-parsed CSV params via global/context, use them
        csv_ctx = getattr(self, '_csv_context', None)
        if csv_ctx is not None:
            params = csv_ctx.get('params_for_current_ue') or {}
            from neoradium import TdlChannel
            # Normalize + reconcile profile with carrier frequency
            try:
                carrier_in = float(params.get('carrier_hz')) if params.get('carrier_hz') is not None else None
            except Exception:
                carrier_in = None
            eff_carrier = carrier_in if carrier_in is not None else float(frequency_hz)
            expected_prof = 'E' if eff_carrier >= 3.0e9 else ('D' if abs(eff_carrier - 2.5e9) < 1e8 else 'A')
            prof_in = str((params.get('tdl_profile') or expected_prof)).strip().upper()
            if prof_in not in ('A','B','C','D','E'):
                prof_in = expected_prof
            # Prefer expected profile for given carrier
            prof = expected_prof
            delay_spread_s = float((params.get('delay_spread_ns') or 100.0) * 1e-9)
            # Clamp delaySpread into a sane range [1e-10, 1e-5]
            delay_spread_s = max(1e-10, min(delay_spread_s, 1e-5))
            num_paths = None
            if params.get('num_paths') is not None:
                try:
                    num_paths = int(params['num_paths'])
                    # Clamp to library typical range [1, 20]
                    num_paths = max(1, min(num_paths, 20))
                except Exception:
                    num_paths = None

            base_params = {
                'profile': prof,
                'txAntennaCount': int(params.get('tx_ant_count') or 1),
                'rxAntennaCount': int(params.get('rx_ant_count') or 1),
                'carrierFreq': eff_carrier,
                'delaySpread': delay_spread_s,
            }
            # Candidate parameter sets: full → reduced → minimal
            candidates = []
            full = dict(base_params)
            if params.get('doppler_shift_hz') and speed_mps > 0:
                try:
                    full['dopplerShift'] = float(params['doppler_shift_hz'])
                except Exception:
                    pass
            if params.get('azimuth_spread_rad') is not None:
                try:
                    full['azimuthSpread'] = float(params['azimuth_spread_rad'])
                except Exception:
                    pass
            if params.get('elevation_spread_rad') is not None:
                try:
                    full['elevationSpread'] = float(params['elevation_spread_rad'])
                except Exception:
                    pass
            # Some implementations may not accept maxDelay/numPaths/kFactor → add conditionally
            if params.get('max_delay_s') is not None:
                try:
                    md = float(params['max_delay_s'])
                    if 0 < md <= 1e-3:
                        full['maxDelay'] = md
                except Exception:
                    pass
            if num_paths is not None:
                full['numPaths'] = num_paths
            if params.get('k_factor_db') is not None:
                try:
                    full['kFactor'] = float(params['k_factor_db'])
                except Exception:
                    pass
            candidates.append(full)
            # Reduced (drop advanced keys)
            reduced = dict(base_params)
            candidates.append(reduced)
            # Reduced without delaySpread (some backends reject custom ds)
            reduced_nods = dict(reduced)
            if 'delaySpread' in reduced_nods:
                reduced_nods.pop('delaySpread')
            candidates.append(reduced_nods)
            # Minimal fallback (use expected profile for carrier, no delaySpread)
            minimal = {
                'profile': prof,
                'txAntennaCount': base_params['txAntennaCount'],
                'rxAntennaCount': base_params['rxAntennaCount'],
                'carrierFreq': base_params['carrierFreq'],
            }
            candidates.append(minimal)

            last_err = None
            for cand in candidates:
                try:
                    channel = TdlChannel(**cand)
                    channel_info = {
                        'method': 'csv_tdl',
                        'p_rx_lin': None,
                        'k_factor_db': params.get('k_factor_db'),
                        'used_params': {k: cand[k] for k in cand.keys()}
                    }
                    return channel, channel_info
                except Exception as e:
                    last_err = e
                    continue
            # If all attempts failed, raise with detail
            raise ValueError(f"CSV TDL creation failed after fallbacks: last_error={last_err}")
        """Enhanced channel method - uses actual DeepMIMO samples - OPTIMIZED"""
        try:
            # 🚀 OPTIMIZATION: Cache samples per scenario+frequency to ensure different scenarios get different samples
            # BUG FIX: Previously used only frequency_hz as cache key, causing different scenarios with same frequency
            # to share identical channel samples (e.g., all 5G scenarios shared 3.5GHz samples)
            scenario_key = scenario_name if scenario_name else "default"
            cache_key = f"{scenario_key}_{frequency_hz}"
            if not hasattr(self, '_sample_cache'):
                self._sample_cache = {}
            
            if cache_key not in self._sample_cache:
                # Initialize DeepMIMO extractor if not already done
                if not hasattr(self, '_deepmimo_extractor'):
                    self._deepmimo_extractor = DeepMIMOChannelExtractor()
                
                # Load a batch of samples once and cache them
                self._sample_cache[cache_key] = self._deepmimo_extractor.sample_channels(
                    frequency_hz=frequency_hz,
                    num_samples=100,  # Load enough samples for typical usage
                    scenario_name=scenario_name
                )
                logger.debug(f"🚀 Cached {len(self._sample_cache[cache_key])} samples for scenario {scenario_key} at {frequency_hz}")
            
            samples = self._sample_cache[cache_key]
            
            # 🚀 Use modular indexing to handle any sample_index
            if samples and len(samples) > 0:
                effective_index = sample_index % len(samples)
                sample = samples[effective_index]
                logger.debug(f"Using cached DeepMIMO sample {effective_index} (from {sample_index}): {len(sample.path_delays)} paths")
            else:
                raise RuntimeError(f"No cached samples available for scenario {scenario_name}. Please ensure DeepMIMO cache is properly generated.")
            
            # Create TDL channel directly (simplified - CDL removed)
            channel = self._create_tdl_channel(
                sample=sample,
                standard=standard,
                frequency_hz=frequency_hz,
                num_tx=num_tx_antennas,
                num_rx=num_rx_antennas,
                speed_mps=speed_mps,
                deterministic_seed=deterministic_seed
            )
            
            if channel is None:
                raise RuntimeError("Failed to create channel")
            
            # Only TDL channels are used in current SISO setup
            channel_type = "tdl"
            
            # Compute aggregate received power from DeepMIMO path powers (dB)
            try:
                p_db = np.array(sample.path_powers, dtype=float).reshape(-1)
                p_rx_lin = float(np.sum(10.0 ** (p_db / 10.0))) if p_db.size > 0 else None
            except Exception:
                p_rx_lin = None

            channel_info = {
                "type": f"neoradium_{channel_type}",
                "method": f"neoradium_{channel_type}",
                "standard": standard,
                "frequency": frequency_hz,
                "sample_index": sample_index,
                "position": sample.position,
                "delay_spread_ns": sample.delay_spread_ns,
                "has_los": sample.has_los,
                "num_paths": len(sample.path_delays),
                "k_factor_db": sample.k_factor_db,
                "p_rx_lin": p_rx_lin
            }
            
            return channel, channel_info
            
        except Exception as e:
            logger.error(f"get_enhanced_channel failed: {e}")
            return None, {"error": str(e)}



    def _create_tdl_channel(self, sample: ChannelSample, standard: str, frequency_hz: float,
                           num_tx: int, num_rx: int, speed_mps: float = 0.0, 
                           deterministic_seed: int = None) -> Union[Any, None]:
        """Create TDL channel using comprehensive DeepMIMO sample data with maximum parameter utilization"""
        
        try:
            # Enhanced profile selection based on standard and DM parameters
            profile, profile_reason = self._select_tdl_profile(sample, standard, frequency_hz)
            
            # Extract comprehensive parameters from DeepMIMO sample
            enhanced_params = self._extract_enhanced_tdl_parameters(sample, standard, frequency_hz)
            
            logger.debug(f"Creating fully enhanced TDL channel:")
            logger.debug(f"  Profile: {profile} ({profile_reason})")
            logger.debug(f"  DM Paths: {enhanced_params['num_paths']}")
            logger.debug(f"  DM Delay spread: {enhanced_params['delay_spread']:.1f}ns")
            logger.debug(f"  DM LOS: {enhanced_params['has_los']}")
            logger.debug(f"  DM K-factor: {enhanced_params['k_factor']}")
            
            from neoradium import TdlChannel
            
            # Primary Strategy: Enhanced profile-based TDL with DM characteristics
            try:
                return self._create_enhanced_profile_tdl(
                    profile, frequency_hz, num_tx, num_rx, enhanced_params, speed_mps, deterministic_seed
                )
            except Exception as profile_error:
                logger.debug(f"Enhanced profile TDL failed: {profile_error}")
            
            # Fallback Strategy: Basic profile TDL
            logger.debug(f"Using basic TDL fallback")
            
            # Prepare base channel parameters
            channel_params = {
                'profile': profile,
                'txAntennaCount': num_tx,
                'rxAntennaCount': num_rx,
                'carrierFreq': float(frequency_hz),
                'delaySpread': float(enhanced_params['delay_spread'])
            }
            
            # Add Doppler effect based on speed
            if speed_mps > 0:
                # Calculate maximum Doppler shift: f_d = v * f_c / c
                max_doppler_hz = speed_mps * frequency_hz / 3e8  # c = 3e8 m/s
                channel_params['dopplerShift'] = float(max_doppler_hz)
                logger.debug(f"🌊 Doppler shift added: {max_doppler_hz:.2f} Hz for {speed_mps} m/s")
            
            # Add deterministic seed for reproducible Doppler analysis
            if deterministic_seed is not None:
                channel_params['seed'] = deterministic_seed
                logger.debug(f"🎲 TDL channel seed set to {deterministic_seed}")
            
            channel = TdlChannel(**channel_params)
            
            logger.info(f"✅ Basic TDL channel created: {profile} profile")
            return channel
            
        except Exception as e:
            logger.error(f"All TDL channel creation strategies failed: {e}")
            return None


    def _create_enhanced_profile_tdl(self, profile: str, frequency_hz: float, 
                                   num_tx: int, num_rx: int, 
                                   enhanced_params: Dict[str, Any], 
                                   speed_mps: float = 0.0,
                                   deterministic_seed: int = None) -> Union[Any, None]:
        """Create enhanced profile-based TDL with DM characteristics"""
        
        from neoradium import TdlChannel
        
        # Base parameters with selected profile
        channel_params = {
            'profile': profile,
            'txAntennaCount': num_tx,
            'rxAntennaCount': num_rx,
            'carrierFreq': float(frequency_hz),
            'delaySpread': float(enhanced_params['delay_spread'])
        }
        
        # Enhanced parameter addition attempts
        enhancements_applied = []
        
        # 1. Try K-factor for LOS scenarios
        if enhanced_params['has_los'] and enhanced_params['k_factor'] is not None:
            try:
                channel_params['kFactor'] = float(enhanced_params['k_factor'])
                enhancements_applied.append("k_factor")
            except:
                pass
        
        # 1.5. Add Doppler effect based on speed
        if speed_mps > 0:
            try:
                # Calculate maximum Doppler shift: f_d = v * f_c / c
                max_doppler_hz = speed_mps * frequency_hz / 3e8  # c = 3e8 m/s
                channel_params['dopplerShift'] = float(max_doppler_hz)
                enhancements_applied.append("doppler_shift")
                logger.debug(f"🌊 Enhanced Doppler shift: {max_doppler_hz:.2f} Hz for {speed_mps} m/s")
            except:
                pass
        
        # 2. Try angle spread parameters
        try:
            spreads = enhanced_params['angle_spreads']
            channel_params['azimuthSpread'] = float(spreads['aoa_azimuth'])
            enhancements_applied.append("azimuth_spread")
        except:
            pass
        
        try:
            spreads = enhanced_params['angle_spreads']
            channel_params['elevationSpread'] = float(spreads['aoa_elevation'])
            enhancements_applied.append("elevation_spread")
        except:
            pass
        
        # 3. Try path-related parameters
        try:
            max_delay_ns = enhanced_params['path_info']['max_delay_ns']
            if max_delay_ns > 100:  # Only if significant
                channel_params['maxDelay'] = float(max_delay_ns * 1e-9)  # Convert to seconds
                enhancements_applied.append("max_delay")
        except:
            pass
        
        try:
            num_paths = enhanced_params['num_paths']
            if 3 <= num_paths <= 20:  # Reasonable range
                channel_params['numPaths'] = int(num_paths)
                enhancements_applied.append("num_paths")
        except:
            pass
        
        # Add deterministic seed for reproducible Doppler analysis
        if deterministic_seed is not None:
            channel_params['seed'] = deterministic_seed
            enhancements_applied.append("deterministic_seed")
            logger.debug(f"🎲 Enhanced TDL channel seed set to {deterministic_seed}")
        
        # Create enhanced TDL channel
        channel = TdlChannel(**channel_params)
        
        logger.debug(f"✅ Enhanced profile TDL created: {profile} + {enhancements_applied}")
        return channel

    def _select_tdl_profile(self, sample: ChannelSample, standard: str, frequency_hz: float) -> Tuple[str, str]:
        """Select appropriate TDL profile based on standard and DM characteristics"""
        
        # Determine environment type based on standard and frequency
        is_wifi = 'wifi' in standard.lower() or frequency_hz in [2.4e9, 5.0e9, 6.0e9]
        is_lte = 'lte' in standard.lower() or frequency_hz in [1.8e9, 2.1e9, 2.6e9]
        is_5g = '5g' in standard.lower() or frequency_hz >= 3.0e9
        
        # 🎯 SIMPLIFIED: One profile per communication standard
        
        # WiFi scenarios - always use profile A
        if is_wifi:
            return "A", "WiFi profile A (simplified)"
        
        # LTE scenarios - always use profile D
        elif is_lte:
            return "D", "LTE profile D (simplified)"
        
        # 5G scenarios - always use profile E  
        elif is_5g:
            return "E", "5G profile E (simplified)"
        
        # Default fallback
        else:
            return "A", "Generic profile A (simplified)"

    def _extract_enhanced_tdl_parameters(self, sample: ChannelSample, standard: str, frequency_hz: float) -> Dict[str, Any]:
        """Extract comprehensive parameters from DeepMIMO sample for enhanced TDL modeling"""
        
        if sample is None:
            # Return sensible defaults if no sample available
            return {
                'delay_spread': 30.0,
                'has_los': False,
                'k_factor': None,
                'num_paths': 3,
                'angle_spreads': {
                    'aoa_azimuth': 0.1,
                    'aod_azimuth': 0.1,
                    'aoa_elevation': 0.1,
                    'aod_elevation': 0.1
                },
                'path_info': {
                    'max_delay_ns': 150.0,
                    'power_range_db': 20.0,
                    'dominant_path_power_db': 0.0
                }
            }
        
        # Extract basic parameters
        delay_spread = sample.delay_spread_ns
        has_los = sample.has_los
        k_factor = sample.k_factor_db
        num_paths = len(sample.path_delays)
        angle_spreads = sample.angle_spreads
        
        # Extract additional path characteristics
        path_info = {}
        if hasattr(sample, 'path_delays') and len(sample.path_delays) > 0:
            path_info['max_delay_ns'] = float(np.max(sample.path_delays) * 1e9)
            path_info['power_range_db'] = float(np.max(sample.path_powers) - np.min(sample.path_powers))
            path_info['dominant_path_power_db'] = float(np.max(sample.path_powers))
        else:
            path_info = {
                'max_delay_ns': 150.0,
                'power_range_db': 20.0,
                'dominant_path_power_db': 0.0
            }
        
        # Validate and constrain parameters to reasonable ranges
        delay_spread = max(1.0, min(1000.0, delay_spread))  # 1ns to 1us
        if k_factor is not None:
            k_factor = max(-10.0, min(30.0, k_factor))  # -10dB to 30dB
        
        logger.debug(f"Extracted enhanced DM parameters:")
        logger.debug(f"  Delay spread: {delay_spread:.1f}ns")
        logger.debug(f"  LOS: {has_los}, K-factor: {k_factor}dB")
        logger.debug(f"  Paths: {num_paths}, Max delay: {path_info['max_delay_ns']:.1f}ns")
        logger.debug(f"  Power range: {path_info['power_range_db']:.1f}dB")
        
        return {
            'delay_spread': delay_spread,
            'has_los': has_los,
            'k_factor': k_factor,
            'num_paths': num_paths,
            'angle_spreads': angle_spreads,
            'path_info': path_info
        }

    def _classify_environment(self, standard: str, frequency_hz: float) -> str:
        """Classify the environment type based on standard and frequency"""
        
        # WiFi typically indoor environments
        if 'wifi' in standard.lower() or frequency_hz in [2.4e9, 5.0e9, 6.0e9]:
            return "indoor_wifi"
        
        # LTE can be indoor or outdoor, typically outdoor/urban
        elif 'lte' in standard.lower() or frequency_hz in [1.8e9, 2.1e9, 2.6e9]:
            return "outdoor_urban_lte"
        
        # 5G typically outdoor, can be urban or rural depending on frequency
        elif '5g' in standard.lower() or frequency_hz >= 3.0e9:
            if frequency_hz >= 24e9:  # mmWave
                return "outdoor_dense_urban_5g_mmwave"
            elif frequency_hz >= 6e9:
                return "outdoor_urban_5g_mid_band"
            else:
                return "outdoor_suburban_5g_low_band"
        
        # Default classification based on frequency
        else:
            if frequency_hz < 1e9:
                return "rural_low_frequency"
            elif frequency_hz < 6e9:
                return "urban_sub6ghz"
            else:
                return "urban_above6ghz"

def get_channel_info():
    """Channel system information"""
    return {
        'enhanced_mode_available': True,
        'neoradium_available': True,
        'sionna_available': True,
        'deepmimo_available': True
    }

CHANNEL_AVAILABLE = True


class ChannelSystem:
    """Main integration class for DeepMIMO + NeoRadium channels"""
    
    def __init__(self, use_deepmimo: bool = True):
        """Initialize the channel system.
        use_deepmimo=False allows CSV-only operation without DeepMIMO installed.
        """
        self._deepmimo_extractor = None
        if use_deepmimo and DEEPMIMO_AVAILABLE:
            self._deepmimo_extractor = DeepMIMOChannelExtractor()
        self._neoradium_generator = ChannelGenerator()
        # 🚀 Removed _cached_samples - using shared cache in neoradium_generator instead
        logger.info("✅ Channel System initialized with DeepMIMO + NeoRadium")
    

    
    def get_samples_by_indices(self, standard: str, frequency_hz: float, 
                              position_indices: List[int], scenario_name: str = None) -> Dict[int, ChannelSample]:
        """Get channel samples for specific position indices - OPTIMIZED"""
        
        # 🚀 OPTIMIZATION: Use the same cached samples from NeoRadium generator
        # BUG FIX: Use scenario+frequency cache key instead of frequency-only to ensure different scenarios
        # with same frequency get different samples (same fix as in NeoRadiumChannelGenerator)
        scenario_key = scenario_name if scenario_name else "default"
        cache_key = f"{scenario_key}_{frequency_hz}"
        
        # Reuse the cache from NeoRadium generator to avoid duplication
        if hasattr(self._neoradium_generator, '_sample_cache') and cache_key in self._neoradium_generator._sample_cache:
            samples = self._neoradium_generator._sample_cache[cache_key]
            logger.debug(f"🚀 Reusing cached samples from NeoRadium generator")
        else:
            # Load samples if not available, prefer compact selected-100 cache
            samples = self._deepmimo_extractor.sample_channels(
                frequency_hz=frequency_hz,
                num_samples=100,  # Prefer exactly 100 if available
                scenario_name=scenario_name
            )
            # Cache in NeoRadium generator for future use
            if not hasattr(self._neoradium_generator, '_sample_cache'):
                self._neoradium_generator._sample_cache = {}
            self._neoradium_generator._sample_cache[cache_key] = samples
            logger.debug(f"🚀 Cached {len(samples)} samples for position-based access")
        
        # Return samples for requested indices using modular indexing
        result = {}
        if samples and len(samples) > 0:
            for idx in position_indices:
                effective_index = idx % len(samples)  # Use modular indexing
                result[idx] = samples[effective_index]
        else:
            logger.warning(f"No samples available, creating dummy samples")
            # Create dummy samples for all requested indices
            dummy_sample = ChannelSample(
                position=(0.0, 0.0, 0.0),
                path_delays=np.array([0.0, 30e-9, 150e-9]),
                path_powers=np.array([0.0, -3.0, -10.0]),
                aoa_phi=np.array([0.0, 45.0, -30.0]),
                aoa_theta=np.array([90.0, 85.0, 95.0]),
                aod_phi=np.array([0.0, -45.0, 30.0]),
                aod_theta=np.array([90.0, 85.0, 95.0]),
                phases=np.array([0.0, np.pi/4, np.pi/2]),
                scenario=scenario_name,
            )
            for idx in position_indices:
                result[idx] = dummy_sample
        
        return result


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
        if not NEORADIUM_AVAILABLE:
            raise RuntimeError("NeoRadium not available")
            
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
        
        # 🔧 Step 2: Safe applyToSignal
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
