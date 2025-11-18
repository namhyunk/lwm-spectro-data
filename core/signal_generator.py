#!/usr/bin/env python3
"""
Improved Signal Generator for LS Data Pipeline

Key improvements over original:
1. Controlled signal diversity (not pure random)
2. Energy preservation (no normalization by default)
3. MCS characteristic optimization
"""

import numpy as np
import logging
import os
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import pickle
from dataclasses import dataclass

# Import actual working modules
from .transmitter import GnuRadioTransmitter
from .sionna_channel_coding import SionnaChannelCoding
from .mcs_configs import MCSManager, get_standard_mcs_dict

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StandardWaveformConfig:
    """Waveform parameters that differentiate wireless standards."""
    sample_rate: float
    samples_per_symbol: int
    preamble: np.ndarray
    preamble_scale: float = 1.0


def _normalize_sequence(x: np.ndarray) -> np.ndarray:
    energy = np.mean(np.abs(x) ** 2)
    if energy == 0:
        return x.astype(np.complex64)
    return (x / np.sqrt(energy)).astype(np.complex64)


def _generate_wifi_preamble() -> np.ndarray:
    # Approximate IEEE 802.11 STF + LTF structure for distinctive bursty signature
    short_pattern = np.array([
        1 + 1j, 1 + 1j, -1 + 1j, -1 + 1j,
        1 - 1j, 1 - 1j, -1 - 1j, -1 - 1j,
        1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j,
        1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j
    ], dtype=np.complex128) / np.sqrt(2)
    stf = np.tile(short_pattern, 10)
    tone_indices = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    ltf_symbol = np.exp(1j * 2 * np.pi * tone_indices / 64)
    ltf = np.tile(ltf_symbol, 2)
    return _normalize_sequence(np.concatenate([stf, ltf]))


def _generate_zadoff_chu_preamble(root: int, seq_len: int, cp_len: int) -> np.ndarray:
    n = np.arange(seq_len)
    zc = np.exp(-1j * np.pi * root * n * (n + 1) / seq_len)
    cp_repeats = (cp_len // seq_len) + 1
    cyclic_prefix = np.tile(zc, cp_repeats)[-cp_len:]
    return _normalize_sequence(np.concatenate([cyclic_prefix, zc]))


def _ensure_numpy_array(data: np.ndarray) -> np.ndarray:
    """Return a NumPy array regardless of TensorFlow/array input."""
    if hasattr(data, "numpy"):
        data = data.numpy()
    return np.asarray(data)


class SignalGenerator:
    """
    Signal generator using GNU Radio and Sionna channel coding.
    
    Features:
    - GNU Radio transmitter for I/Q generation
    - Sionna channel coding
    - Random PRBS start points (main_datagen style)
    - Optional energy normalization control
    """
    
    def __init__(self, 
                 prbs_path: str = None,
                 energy_normalization: bool = False,
                 seed: int = 42):
        """
        Initialize signal generator.
        
        Args:
            prbs_path: Path to PRBS data file
            energy_normalization: Whether to apply energy normalization
            seed: Random seed for reproducibility
        """
        self.prbs_path = prbs_path or self._get_default_prbs_path()
        self.energy_normalization = energy_normalization
        self.seed = seed
        
        # Load PRBS data
        self._load_prbs_data()
        self.samples_per_symbol = 8  # GNU Radio discrete modulators output 8-sample waveforms
        self.standard_waveform_configs = self._build_standard_waveform_configs()
        
        # Initialize MCS Manager
        self.mcs_manager = MCSManager()
        
        # Set default standard
        self.current_standard = "LTE"  # Default to LTE
        self.mcs_configs = get_standard_mcs_dict(self.current_standard)
        self.current_waveform_config = self.standard_waveform_configs[self.current_standard]
        
        logger.info(f"🚀 Signal Generator initialized")
        logger.info(f"   Energy normalization: {self.energy_normalization}")
        logger.info(f"   Signal generation: 100% random start points (main_datagen style)")
        logger.info(f"   Current standard: {self.current_standard}")
        logger.info(f"   Available MCS: {list(self.mcs_configs.keys())}")
    
    def set_standard(self, standard: str):
        """Change the wireless standard and update MCS configurations"""
        if standard not in ["WiFi", "LTE", "5G"]:
            raise ValueError(f"Unknown standard: {standard}. Available: WiFi, LTE, 5G")
        
        self.current_standard = standard
        self.mcs_configs = get_standard_mcs_dict(standard)
        self.current_waveform_config = self.standard_waveform_configs[standard]
        
        logger.info(f"📡 Standard changed to: {standard}")
        logger.info(f"   Available MCS: {list(self.mcs_configs.keys())}")
    
    def get_available_standards(self) -> List[str]:
        """Get list of available wireless standards"""
        return ["WiFi", "LTE", "5G"]
    
    def get_mcs_summary(self) -> Dict[str, int]:
        """Get summary of MCS configurations by standard"""
        summary = {}
        for standard in self.get_available_standards():
            configs = self.mcs_manager.get_mcs_configs(standard)
            summary[standard] = len(configs)
        return summary
    
    def _get_default_prbs_path(self) -> str:
        """Get default PRBS file path."""
        # Try to find PRBS file in common locations
        possible_paths = [
            "/Users/namhyunk/Documents/GitHub/new_LWM/source_material/itu_prbs15.dat",
            "./source_material/itu_prbs15.dat",
            "../new_LWM/source_material/itu_prbs15.dat"
        ]
        
        for path in possible_paths:
            if Path(path).exists():
                return path
        
        raise FileNotFoundError("PRBS file not found. Please specify prbs_path.")
    
    def _load_prbs_data(self):
        """Load PRBS data from file."""
        try:
            with open(self.prbs_path, 'rb') as f:
                self.prbs_data = f.read()
            self.base_prbs_bits = np.unpackbits(np.frombuffer(self.prbs_data, dtype=np.uint8))
            logger.info(f"✅ Loaded PRBS data: {len(self.prbs_data)} bytes -> {len(self.base_prbs_bits)} bits")
        except Exception as e:
            logger.error(f"❌ Failed to load PRBS data: {e}")
            raise

    def _build_standard_waveform_configs(self) -> Dict[str, StandardWaveformConfig]:
        # Standard-compliant preamble power (0 dB relative to data)
        # IEEE 802.11: STF/LTF at same power as data
        # 3GPP LTE (TS 36.211): PSS/SSS at 0 dB
        # 3GPP 5G NR (TS 38.211): PSS/SSS at 0 dB
        default_scale = 1.0  # Standard-compliant: same power as data
        return {
            "WiFi": StandardWaveformConfig(
                sample_rate=20e6,
                samples_per_symbol=self.samples_per_symbol,
                preamble=_generate_wifi_preamble(),
                preamble_scale=default_scale
            ),
            "LTE": StandardWaveformConfig(
                sample_rate=30.72e6,
                samples_per_symbol=self.samples_per_symbol,
                preamble=_generate_zadoff_chu_preamble(root=25, seq_len=127, cp_len=160),
                preamble_scale=default_scale
            ),
            "5G": StandardWaveformConfig(
                sample_rate=61.44e6,
                samples_per_symbol=self.samples_per_symbol,
                preamble=_generate_zadoff_chu_preamble(root=29, seq_len=127, cp_len=144),
                preamble_scale=default_scale
            ),
        }

    def _get_prbs_bits(self, count: int) -> np.ndarray:
        repeats = (count // len(self.base_prbs_bits)) + 1
        return np.tile(self.base_prbs_bits, repeats)[:count]
    
    def generate_mcs_signals(self, 
                           mcs_name: str,
                           num_signals: int,
                           vec_length: int = 32768,
                           standard: str = "LTE") -> Tuple[List[np.ndarray], List[str]]:
        """
        Generate I/Q signals for a specific MCS with improved strategy.
        
        Args:
            mcs_name: MCS identifier (e.g., 'QPSK_1/2')
            num_signals: Total number of signals to generate
            vec_length: Length of each I/Q vector
            standard: Wireless standard ('WiFi', 'LTE', '5G')
            
        Returns:
            (signals, labels): Generated I/Q signals and corresponding labels
        """
        if mcs_name not in self.mcs_configs:
            raise ValueError(f"Unknown MCS: {mcs_name}. Available: {list(self.mcs_configs.keys())}")
        
        config = self.mcs_configs[mcs_name]
        logger.info(f"🎯 Generating {num_signals} signals for {mcs_name}")
        
        # Generate all signals with random start points
        logger.info(f"   Generating {num_signals} signals with random start points")
        
        signals = []
        labels = []
        
        waveform_config = self.standard_waveform_configs[standard]
        preamble = waveform_config.preamble.astype(np.complex64)
        if waveform_config.preamble_scale != 1.0:
            preamble *= waveform_config.preamble_scale
        preamble_len = len(preamble)
        if preamble_len >= vec_length:
            raise ValueError(f"Vector length {vec_length} too short for preamble ({preamble_len} samples)")

        payload_vec_length = vec_length - preamble_len

        # Generate base I/Q sequence (payload only)
        sequence = self._generate_iq_sequence(
            config['modulation'], 
            config['code_rate'],
            payload_vec_length * (num_signals + 10),  # Extra margin for random cropping
            standard,
            payload_only=True
        )
        
        # Generate all signals with random start points
        random_signals = self._generate_random_signals(
            sequence, num_signals, vec_length, mcs_name, preamble
        )
        signals.extend(random_signals)
        labels.extend([mcs_name] * len(random_signals))
        
        # Remove energy normalization (preserve original signal power)
        
        logger.info(f"✅ Generated {len(signals)} {mcs_name} signals")
        return signals, labels
    
    def _generate_iq_sequence(self, modulation: str, code_rate: float, 
                            target_length: int, standard: str, payload_only: bool = False) -> np.ndarray:
        """Generate I/Q sequence using GNU Radio and Sionna channel coding."""
        
        logger.info(f"   Generating I/Q sequence: {modulation}, rate={code_rate}")
        
        # Find matching MCS config
        mcs_config = None
        for mcs_name, config in self.mcs_configs.items():
            if config['modulation'] == modulation and config['code_rate'] == code_rate:
                mcs_config = config
                break
        
        if mcs_config is None:
            raise ValueError(f"No MCS config found for {modulation} with rate {code_rate}")
        
        waveform_config = self.standard_waveform_configs[standard]
        preamble_len = len(waveform_config.preamble) if not payload_only else 0

        payload_target = max(target_length, 4096)
        sequence_length = max(int(payload_target * 2), 10000)  # Reduced from 500000 to 10000

        # Calculate required coded bits for target_length (with margin)
        bits_per_symbol = mcs_config["bits_per_symbol"]
        samples_per_symbol = waveform_config.samples_per_symbol
        
        # Calculate how many coded bits we need for target_length samples
        # Add 20% margin to ensure we have enough
        symbols_needed = int(np.ceil(sequence_length / samples_per_symbol)) * 1.2
        coded_bits_needed = int(symbols_needed * bits_per_symbol)
        
        # Calculate source bits needed (accounting for code rate)
        # Use a conservative estimate: code_rate typically makes coded_bits larger
        # For rate 1/3, coded_bits = source_bits * 3, so source_bits = coded_bits / 3
        # Add extra margin to ensure we have enough after coding
        estimated_code_rate = code_rate if code_rate > 0 else 0.5
        source_bits_needed = int(coded_bits_needed / estimated_code_rate * 1.5)  # 50% extra margin
        
        logger.info(f"   Calculating bit requirements:")
        logger.info(f"   • Target samples: {sequence_length}")
        logger.info(f"   • Symbols needed: {symbols_needed:.0f}")
        logger.info(f"   • Coded bits needed: {coded_bits_needed}")
        logger.info(f"   • Source bits needed: {source_bits_needed}")

        prbs_bits = self._get_prbs_bits(source_bits_needed)

        # Use channel coding cache
        cache_key = (standard, modulation, code_rate)
        cache_filename = f"{standard}_{modulation}_rate{float(code_rate):.3f}.pkl".replace("/", "_")
        cache_filepath = os.path.join("./channel_coding_cache", cache_filename)
        
        # Check cache
        cached_bits = None
        if os.path.exists(cache_filepath):
            logger.info(f"💾 Loading channel coding from cache: {cache_filename}")
            try:
                with open(cache_filepath, 'rb') as f:
                    cached_bits, cached_rate = pickle.load(f)
                cached_bits = _ensure_numpy_array(cached_bits)
                cached_rate = float(cached_rate)
                logger.info(f"   ✅ Loaded cached coding: {len(cached_bits)} bits (rate: {cached_rate:.3f})")
            except Exception as e:
                logger.warning(f"⚠️ Cache load failed, generating: {e}")
                cached_bits = None
        
        # Generate if not in cache or if cached bits are insufficient
        if cached_bits is None or len(cached_bits) < coded_bits_needed:
            if cached_bits is not None:
                logger.info(f"   ⚠️ Cached bits ({len(cached_bits)}) insufficient, generating more...")
            
            logger.info(f"🔐 Applying channel coding at rate {float(code_rate):.3f} to {len(prbs_bits)} bits...")
            channel_coder = SionnaChannelCoding()
            seed = hash((standard, modulation, str(code_rate))) % (2**32)
            
            coded_bits, actual_rate = channel_coder.apply_channel_coding(
                prbs_bits, standard, modulation, code_rate, seed
            )
            coded_bits = _ensure_numpy_array(coded_bits)
            actual_rate = float(actual_rate)
            
            # Save to cache
            try:
                os.makedirs(os.path.dirname(cache_filepath), exist_ok=True)
                with open(cache_filepath, 'wb') as f:
                    pickle.dump((coded_bits, actual_rate), f)
                logger.info(f"💾 Cached channel coding: {cache_filename}")
            except Exception as e:
                logger.warning(f"⚠️ Cache save failed: {e}")
        else:
            # Use cached bits
            coded_bits = cached_bits
            actual_rate = cached_rate
        
        # Verify we have enough coded bits
        if len(coded_bits) < coded_bits_needed:
            logger.warning(f"   ⚠️ Generated {len(coded_bits)} coded bits, but need {coded_bits_needed}")
            logger.warning(f"   Will use available bits (signal may be shorter than requested)")
        
        logger.info(f"   ✅ Channel coding completed: {len(prbs_bits)} -> {len(coded_bits)} bits")
        logger.info(f"   Actual code rate: {actual_rate:.3f}")
        
        bits_to_use = coded_bits.astype(np.uint8)

        # Generate I/Q sequence using GNU Radio transmitter
        logger.info(f"   Starting GNU Radio transmitter...")
        logger.info(f"   Target length: {sequence_length} I/Q samples")
        logger.info(f"   Modulation: {modulation}")
        
        gnu_radio_tx = GnuRadioTransmitter(modulation)
        logger.info(f"   Generating I/Q signal (this may take a moment)...")
        
        iq_sequence = gnu_radio_tx.generate_signal_from_bits(bits_to_use, sequence_length + preamble_len)

        if iq_sequence is None or len(iq_sequence) == 0:
            raise RuntimeError(f"GNU Radio transmitter failed for {modulation}")
            
        logger.info(f"   ✅ GNU Radio completed: {len(iq_sequence)} I/Q samples generated")
        
        # Drop preamble if payload_only
        if payload_only and preamble_len > 0:
            iq_sequence = iq_sequence[preamble_len:]

        required_length = max(sequence_length, payload_target)
        if len(iq_sequence) < required_length:
            logger.info(f"   Extending sequence: {len(iq_sequence)} -> {required_length}")
            repeat_factor = (required_length // len(iq_sequence)) + 1
            iq_sequence = np.tile(iq_sequence, repeat_factor)
        iq_sequence = iq_sequence[:required_length]

        logger.info(f"   Final payload sequence length: {len(iq_sequence)}")
        return iq_sequence.astype(np.complex64)
    

    

    
    def _generate_random_signals(self, sequence: np.ndarray,
                               num_signals: int, vec_length: int,
                               mcs_name: str,
                               preamble: Optional[np.ndarray] = None) -> List[np.ndarray]:
        """Generate signals with random start points."""
        
        signals = []
        preamble = None if preamble is None else preamble.astype(np.complex64)
        payload_length = vec_length if preamble is None else vec_length - len(preamble)
        if payload_length <= 0:
            raise ValueError("Vector length must be greater than preamble length")

        max_start = len(sequence) - payload_length
        if max_start <= 0:
            raise ValueError("Sequence too short for requested vector length")
        
        # Set seed for reproducibility (same for all MCS for fair comparison)
        np.random.seed(self.seed)
        
        # Generate random start points
        logger.info(f"   Extracting {num_signals} signals from sequence...")
        start_points = np.random.randint(0, max_start, num_signals)
        
        # Safe logging (based on array size)
        if len(start_points) == 1:
            logger.info(f"   Random start index: {start_points[0]}")
        elif len(start_points) <= 3:
            logger.info(f"   Random start indices: {start_points.tolist()}")
        else:
            logger.info(f"   Random start indices: [{start_points[0]}, {start_points[1]}, ..., {start_points[-1]}]")
        
        for i, start_idx in enumerate(start_points):
            if i % 20 == 0:  # Progress update every 20 signals
                logger.info(f"   Extracting signal {i+1}/{num_signals}...")
            payload = sequence[start_idx:start_idx + payload_length]
            if preamble is not None:
                signal = np.concatenate([preamble, payload])
            else:
                signal = payload
            signals.append(signal.astype(np.complex64))
        
        logger.info(f"   ✅ Extracted {len(signals)} signals with random start points")
        return signals
    

    
    def validate_mcs_separation(self, signals_dict: Dict[str, List[np.ndarray]]) -> Dict[str, float]:
        """
        Validate MCS separation quality in generated signals.
        
        Args:
            signals_dict: Dictionary mapping MCS names to signal lists
            
        Returns:
            Dictionary with separation quality metrics
        """
        logger.info("🔬 Validating MCS separation...")
        
        # Calculate energy statistics per MCS
        mcs_energies = {}
        for mcs_name, signals in signals_dict.items():
            energies = [np.sum(np.abs(signal)) for signal in signals]
            mcs_energies[mcs_name] = {
                'mean': np.mean(energies),
                'std': np.std(energies),
                'min': np.min(energies),
                'max': np.max(energies)
            }
        
        # Calculate separation metrics
        mcs_names = list(mcs_energies.keys())
        if len(mcs_names) < 2:
            logger.warning("Need at least 2 MCS types for separation analysis")
            return {}
        
        # Inter-MCS energy differences
        inter_mcs_diffs = []
        for i in range(len(mcs_names)):
            for j in range(i+1, len(mcs_names)):
                diff = abs(mcs_energies[mcs_names[i]]['mean'] - 
                          mcs_energies[mcs_names[j]]['mean'])
                inter_mcs_diffs.append(diff)
        
        # Intra-MCS energy variations
        intra_mcs_vars = [stats['std'] for stats in mcs_energies.values()]
        
        # Separation ratio
        inter_mean = np.mean(inter_mcs_diffs) if inter_mcs_diffs else 0
        intra_mean = np.mean(intra_mcs_vars) if intra_mcs_vars else 1
        separation_ratio = inter_mean / intra_mean if intra_mean > 0 else 0
        
        metrics = {
            'separation_ratio': separation_ratio,
            'inter_mcs_difference': inter_mean,
            'intra_mcs_variation': intra_mean,
            'mcs_energy_stats': mcs_energies
        }
        
        logger.info(f"📊 Separation ratio: {separation_ratio:.3f}")
        if separation_ratio > 2.0:
            logger.info("✅ Good MCS separation")
        elif separation_ratio > 1.2:
            logger.info("⚠️ Moderate MCS separation")
        else:
            logger.warning("❌ Poor MCS separation")
        
        return metrics

def main():
    """Example usage of SignalGenerator."""
    
    logging.basicConfig(level=logging.INFO)
    
    # Initialize generator
    generator = SignalGenerator(
        energy_normalization=False,  # Keep energy differences!
        seed=42
    )
    
    # Generate signals for multiple MCS
    all_signals = {}
    all_labels = {}
    
    mcs_list = ['QPSK_1/2', 'QAM16_3/4', 'QAM64_2/3']
    
    for mcs_name in mcs_list:
        signals, labels = generator.generate_mcs_signals(
            mcs_name=mcs_name,
            num_signals=100,
            vec_length=32768
        )
        all_signals[mcs_name] = signals
        all_labels[mcs_name] = labels
    
    # Validate separation
    metrics = generator.validate_mcs_separation(all_signals)
    
    print(f"\n🎯 Final Results:")
    print(f"   MCS Separation Ratio: {metrics.get('separation_ratio', 0):.3f}")
    print(f"   Inter-MCS Difference: {metrics.get('inter_mcs_difference', 0):.3f}")
    print(f"   Intra-MCS Variation: {metrics.get('intra_mcs_variation', 0):.3f}")

if __name__ == "__main__":
    main()
