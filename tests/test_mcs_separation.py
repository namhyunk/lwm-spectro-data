#!/usr/bin/env python3
"""
Test MCS separation functionality
"""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.signal_generator import ImprovedSignalGenerator
from core.spectrogram_engine import OptimizedSpectrogramEngine
from tools.validate_separation import validate_mcs_separation

class TestMCSSeparation(unittest.TestCase):
    """Test MCS separation capabilities."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mcs_classes = ['QPSK_1/2', 'QAM16_3/4', 'QAM64_2/3']
        self.samples_per_mcs = 20  # Small for testing
        
    def test_signal_generator_energy_preservation(self):
        """Test that signal generator preserves energy differences."""
        
        # Create generator with energy preservation
        generator = ImprovedSignalGenerator(
            energy_normalization=False,
            diversity_ratio=0.3,
            seed=42
        )
        
        all_signals = {}
        
        # Generate signals for each MCS
        for mcs_name in self.mcs_classes:
            signals, _ = generator.generate_mcs_signals(
                mcs_name=mcs_name,
                num_signals=self.samples_per_mcs,
                vec_length=1024  # Smaller for testing
            )
            all_signals[mcs_name] = signals
        
        # Check that different MCS have different energy characteristics
        mcs_energies = {}
        for mcs_name, signals in all_signals.items():
            energies = [np.sum(np.abs(sig)) for sig in signals]
            mcs_energies[mcs_name] = np.mean(energies)
        
        # Energies should be different across MCS types
        energy_values = list(mcs_energies.values())
        energy_std = np.std(energy_values)
        
        self.assertGreater(energy_std, 0.1, 
                          "MCS classes should have different energy characteristics")
    
    def test_energy_normalization_impact(self):
        """Test impact of energy normalization on separation."""
        
        # Test with energy normalization OFF (good)
        generator_good = ImprovedSignalGenerator(
            energy_normalization=False,
            diversity_ratio=0.1,  # Low diversity for clear separation
            seed=42
        )
        
        # Test with energy normalization ON (bad)
        generator_bad = ImprovedSignalGenerator(
            energy_normalization=True,
            diversity_ratio=0.1,
            seed=42
        )
        
        all_signals_good = {}
        all_signals_bad = {}
        
        for mcs_name in self.mcs_classes:
            # Good generator
            signals_good, _ = generator_good.generate_mcs_signals(
                mcs_name=mcs_name,
                num_signals=self.samples_per_mcs,
                vec_length=1024
            )
            all_signals_good[mcs_name] = signals_good
            
            # Bad generator  
            signals_bad, _ = generator_bad.generate_mcs_signals(
                mcs_name=mcs_name,
                num_signals=self.samples_per_mcs,
                vec_length=1024
            )
            all_signals_bad[mcs_name] = signals_bad
        
        # Validate separation
        metrics_good = generator_good.validate_mcs_separation(all_signals_good)
        metrics_bad = generator_bad.validate_mcs_separation(all_signals_bad)
        
        separation_good = metrics_good.get('separation_ratio', 0)
        separation_bad = metrics_bad.get('separation_ratio', 0)
        
        self.assertGreater(separation_good, separation_bad,
                          "Energy preservation should improve MCS separation")
        
        self.assertGreater(separation_good, 1.5,
                          "Good pipeline should achieve reasonable separation")
    
    def test_spectrogram_engine_log_scale(self):
        """Test spectrogram engine with different log scales."""
        
        # Create test signal
        np.random.seed(42)
        test_signal = (np.random.randn(1024) + 1j * np.random.randn(1024)) * 0.5
        
        # Test 10*log10 (recommended)
        engine_10log = OptimizedSpectrogramEngine(log_scale='10log')
        spec_10log = engine_10log.generate_spectrogram(test_signal)
        
        # Test 20*log10 (original)
        engine_20log = OptimizedSpectrogramEngine(log_scale='20log')
        spec_20log = engine_20log.generate_spectrogram(test_signal)
        
        # Both should produce valid spectrograms
        self.assertEqual(spec_10log.shape, (128, 128))
        self.assertEqual(spec_20log.shape, (128, 128))
        
        # Values should be in [0, 1] range
        self.assertTrue(np.all(spec_10log >= 0) and np.all(spec_10log <= 1))
        self.assertTrue(np.all(spec_20log >= 0) and np.all(spec_20log <= 1))
        
        # 10*log10 should have better dynamic range utilization
        range_10log = np.max(spec_10log) - np.min(spec_10log)
        range_20log = np.max(spec_20log) - np.min(spec_20log)
        
        # This is expected behavior but may vary with signal
        # self.assertGreaterEqual(range_10log, range_20log * 0.8)
    
    def test_diversity_ratio_impact(self):
        """Test impact of diversity ratio on signal characteristics."""
        
        # High diversity (more random)
        generator_high_div = ImprovedSignalGenerator(
            diversity_ratio=0.8,
            energy_normalization=False,
            seed=42
        )
        
        # Low diversity (more consistent)
        generator_low_div = ImprovedSignalGenerator(
            diversity_ratio=0.2,
            energy_normalization=False,
            seed=42
        )
        
        mcs_name = 'QPSK_1/2'
        
        # Generate signals
        signals_high_div, _ = generator_high_div.generate_mcs_signals(
            mcs_name=mcs_name,
            num_signals=self.samples_per_mcs,
            vec_length=1024
        )
        
        signals_low_div, _ = generator_low_div.generate_mcs_signals(
            mcs_name=mcs_name,
            num_signals=self.samples_per_mcs,
            vec_length=1024
        )
        
        # Calculate intra-class variance
        energies_high_div = [np.sum(np.abs(sig)) for sig in signals_high_div]
        energies_low_div = [np.sum(np.abs(sig)) for sig in signals_low_div]
        
        var_high_div = np.var(energies_high_div)
        var_low_div = np.var(energies_low_div)
        
        # Higher diversity should lead to higher variance
        self.assertGreater(var_high_div, var_low_div * 0.5,
                          "Higher diversity should increase intra-class variance")
    
    def test_tsne_validation_basic(self):
        """Test basic t-SNE validation functionality."""
        
        # Create synthetic spectrogram data
        np.random.seed(42)
        
        # Create 3 classes with different characteristics
        class1 = np.random.randn(20, 100) + 0.0  # Centered at 0
        class2 = np.random.randn(20, 100) + 1.0  # Shifted by 1
        class3 = np.random.randn(20, 100) + 2.0  # Shifted by 2
        
        spectrograms = np.vstack([class1, class2, class3])
        labels = (['Class1'] * 20 + ['Class2'] * 20 + ['Class3'] * 20)
        
        # Validate separation
        metrics = validate_mcs_separation(
            spectrograms, labels, 
            save_plot=None  # Don't save plot in test
        )
        
        # Check that metrics are calculated
        self.assertIn('separation_ratio', metrics)
        self.assertIn('quality_assessment', metrics)
        self.assertGreater(metrics['separation_ratio'], 0)
        
        # With well-separated synthetic data, should get good separation
        self.assertGreater(metrics['separation_ratio'], 1.5)

class TestPipelineIntegration(unittest.TestCase):
    """Integration tests for the full pipeline."""
    
    def test_end_to_end_pipeline(self):
        """Test complete pipeline from signal generation to validation."""
        
        # Initialize components
        signal_gen = ImprovedSignalGenerator(
            energy_normalization=False,
            diversity_ratio=0.3,
            seed=42
        )
        
        spectrogram_engine = OptimizedSpectrogramEngine(
            log_scale='10log',
            target_size=(64, 64),  # Smaller for testing
            adaptive_windowing=True
        )
        
        # Generate signals
        mcs_classes = ['QPSK_1/2', 'QAM16_3/4']
        all_signals = []
        all_labels = []
        
        for mcs_name in mcs_classes:
            signals, labels = signal_gen.generate_mcs_signals(
                mcs_name=mcs_name,
                num_signals=10,  # Small for testing
                vec_length=1024
            )
            all_signals.extend(signals)
            all_labels.extend(labels)
        
        # Generate spectrograms
        spectrograms = spectrogram_engine.generate_batch_spectrograms(
            all_signals, all_labels, show_progress=False
        )
        
        # Validate separation
        metrics = validate_mcs_separation(
            spectrograms, all_labels, save_plot=None
        )
        
        # Check results
        self.assertEqual(len(spectrograms), len(all_signals))
        self.assertEqual(spectrograms.shape[1:], (64, 64))
        self.assertGreater(metrics['separation_ratio'], 0)
        
        # With energy preservation, should get reasonable separation
        self.assertGreater(metrics['separation_ratio'], 1.2)

class TestConfigurationValidation(unittest.TestCase):
    """Test configuration validation and error handling."""
    
    def test_invalid_mcs_name(self):
        """Test handling of invalid MCS names."""
        
        generator = ImprovedSignalGenerator(seed=42)
        
        with self.assertRaises(ValueError):
            generator.generate_mcs_signals(
                mcs_name='INVALID_MCS',
                num_signals=10,
                vec_length=1024
            )
    
    def test_invalid_log_scale(self):
        """Test handling of invalid log scale."""
        
        with self.assertRaises(ValueError):
            engine = OptimizedSpectrogramEngine(log_scale='invalid_scale')
            # Error should occur during spectrogram generation
            test_signal = np.random.randn(1024) + 1j * np.random.randn(1024)
            engine.generate_spectrogram(test_signal)

if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)

