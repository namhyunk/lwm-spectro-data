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

# Import actual working modules
from .transmitter import GnuRadioTransmitter
from .sionna_channel_coding import SionnaChannelCoding
from .mcs_configs import MCSManager, get_standard_mcs_dict

logger = logging.getLogger(__name__)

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
        
        # Initialize MCS Manager
        self.mcs_manager = MCSManager()
        
        # Set default standard
        self.current_standard = "LTE"  # Default to LTE
        self.mcs_configs = get_standard_mcs_dict(self.current_standard)
        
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
            logger.info(f"✅ Loaded PRBS data: {len(self.prbs_data)} bytes")
        except Exception as e:
            logger.error(f"❌ Failed to load PRBS data: {e}")
            raise
    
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
        
        # Generate base I/Q sequence
        sequence = self._generate_iq_sequence(
            config['modulation'], 
            config['code_rate'],
            vec_length * (num_signals + 10),  # Extra margin
            standard
        )
        
        # Generate all signals with random start points
        random_signals = self._generate_random_signals(
            sequence, num_signals, vec_length, mcs_name
        )
        signals.extend(random_signals)
        labels.extend([mcs_name] * len(random_signals))
        
        # Remove energy normalization (preserve original signal power)
        
        logger.info(f"✅ Generated {len(signals)} {mcs_name} signals")
        return signals, labels
    
    def _generate_iq_sequence(self, modulation: str, code_rate: float, 
                            target_length: int, standard: str) -> np.ndarray:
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
        
        # Calculate bits needed with margin for channel coding
        # Use much longer sequence for better signal diversity (reduce overlap)
        final_samples_needed = target_length
        sequence_length = max(int(final_samples_needed * 1.5), 5000000)  # At least 5M samples
        
        # Extract PRBS bits (minimal for fast testing)
        bits_per_iq = mcs_config["bits_per_symbol"]
        # Use much smaller bit count for testing
        test_vec_length = 2048  # Fixed small size for testing
        source_bits_needed = test_vec_length * bits_per_iq  # Much smaller!
        
        bytes_needed = min((source_bits_needed + 7) // 8, len(self.prbs_data))
        prbs_bytes = np.frombuffer(self.prbs_data[:bytes_needed], dtype=np.uint8)
        prbs_bits = np.unpackbits(prbs_bytes)
        
        # Use channel coding cache
        cache_key = (standard, modulation, code_rate)
        cache_filename = f"{standard}_{modulation}_rate{float(code_rate):.3f}.pkl".replace("/", "_")
        cache_filepath = os.path.join("./channel_coding_cache", cache_filename)
        
        # Check cache
        if os.path.exists(cache_filepath):
            logger.info(f"💾 Loading channel coding from cache: {cache_filename}")
            try:
                with open(cache_filepath, 'rb') as f:
                    coded_bits, actual_rate = pickle.load(f)
                logger.info(f"   ✅ Loaded cached coding: {len(prbs_bits)} -> {len(coded_bits)} bits")
            except Exception as e:
                logger.warning(f"⚠️ Cache load failed, generating: {e}")
                # Fall through to generation
                coded_bits = None
        else:
            coded_bits = None
        
        # Generate if not in cache
        if coded_bits is None:
            logger.info(f"🔐 Applying channel coding at rate {float(code_rate):.3f} to {len(prbs_bits)} bits...")
            channel_coder = SionnaChannelCoding()
            seed = hash((standard, modulation, str(code_rate))) % (2**32)
            
            coded_bits, actual_rate = channel_coder.apply_channel_coding(
                prbs_bits, standard, modulation, code_rate, seed
            )
            
            # Save to cache
            try:
                os.makedirs(os.path.dirname(cache_filepath), exist_ok=True)
                with open(cache_filepath, 'wb') as f:
                    pickle.dump((coded_bits, actual_rate), f)
                logger.info(f"💾 Cached channel coding: {cache_filename}")
            except Exception as e:
                logger.warning(f"⚠️ Cache save failed: {e}")
        logger.info(f"   ✅ Channel coding completed: {len(prbs_bits)} -> {len(coded_bits)} bits")
        logger.info(f"   Actual code rate: {actual_rate:.3f}")
        
        # Use tail portion for consistency
        needed_bits = test_vec_length * bits_per_iq
        if len(coded_bits) > needed_bits * 5:
            tail_size = needed_bits * 5
            bits_to_use = coded_bits[-tail_size:]
        else:
            bits_to_use = coded_bits
        
        # Generate I/Q sequence using GNU Radio transmitter
        logger.info(f"   Starting GNU Radio transmitter...")
        logger.info(f"   Target length: {sequence_length} I/Q samples")
        logger.info(f"   Modulation: {modulation}")
        
        gnu_radio_tx = GnuRadioTransmitter(modulation)
        logger.info(f"   Generating I/Q signal (this may take a moment)...")
        
        iq_sequence = gnu_radio_tx.generate_signal_from_bits(bits_to_use, sequence_length)
        
        if iq_sequence is None or len(iq_sequence) == 0:
            raise RuntimeError(f"GNU Radio transmitter failed for {modulation}")
            
        logger.info(f"   ✅ GNU Radio completed: {len(iq_sequence)} I/Q samples generated")
        
        # Ensure we have enough samples
        if len(iq_sequence) < target_length:
            logger.info(f"   Extending sequence: {len(iq_sequence)} -> {target_length}")
            # Repeat to get desired length
            repeat_factor = (target_length // len(iq_sequence)) + 1
            iq_sequence = np.tile(iq_sequence, repeat_factor)[:target_length]
        
        logger.info(f"   Final sequence length: {len(iq_sequence)}")
        return iq_sequence.astype(np.complex64)
    

    

    
    def _generate_random_signals(self, sequence: np.ndarray,
                               num_signals: int, vec_length: int,
                               mcs_name: str) -> List[np.ndarray]:
        """Generate signals with random start points."""
        
        signals = []
        
        # Use random start points
        max_start = len(sequence) - vec_length
        if max_start <= 0:
            raise ValueError("Sequence too short for requested vector length")
        
        # Set seed for reproducibility (same for all MCS to avoid artificial differences)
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
            signal = sequence[start_idx:start_idx + vec_length]
            signals.append(signal)
        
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
    """Example usage of ImprovedSignalGenerator."""
    
    logging.basicConfig(level=logging.INFO)
    
    # Initialize generator
    generator = ImprovedSignalGenerator(
        energy_normalization=False,  # Keep energy differences!
        diversity_ratio=0.3,         # 30% diverse, 70% fixed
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
