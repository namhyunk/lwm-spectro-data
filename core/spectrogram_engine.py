#!/usr/bin/env python3
"""
Optimized Spectrogram Engine for LS Data Pipeline

Key improvements:
1. 10*log10 scale (better than 20*log10)
2. Adaptive windowing per MCS type
3. Energy-preserving normalization
4. Quality-driven parameter selection
"""

import numpy as np
import logging
from scipy import signal
from typing import Dict, List, Tuple, Optional, Union
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

class SpectrogramEngine:
    """
    Spectrogram generation engine.
    
    Features:
    - 10*log10 scale
    - Windowing based on signal characteristics
    - Normalization options
    - Quality assessment
    """
    
    def __init__(self,
                 log_scale: str = '10log',
                 fs: float = 200e3,
                 target_size: Tuple[int, int] = (128, 128),
                 adaptive_windowing: bool = True):
        """
        Initialize optimized spectrogram engine.
        
        Args:
            log_scale: '10log' (recommended) or '20log' 
            fs: Sampling frequency
            target_size: Target spectrogram size (freq_bins, time_bins)
            adaptive_windowing: Enable MCS-adaptive windowing
        """
        self.log_scale = log_scale
        self.fs = fs
        self.target_size = target_size
        self.adaptive_windowing = adaptive_windowing
        
        # Optimal windowing parameters per MCS type
        self.mcs_window_configs = {
            'QPSK': {'nperseg': 32, 'noverlap': 24, 'window': 'hann'},
            'QAM16': {'nperseg': 32, 'noverlap': 24, 'window': 'hann'}, 
            'QAM64': {'nperseg': 32, 'noverlap': 24, 'window': 'hann'},
            'QAM256': {'nperseg': 32, 'noverlap': 24, 'window': 'hann'},
            'default': {'nperseg': 32, 'noverlap': 24, 'window': 'hann'}
        }
        
        # FFT size options
        self.fft_sizes = [128, 256, 512, 1024]
        self.default_fft_size = 512
        
        logger.info(f"🎨 Spectrogram Engine initialized")
        logger.info(f"   Log scale: {self.log_scale}")
        logger.info(f"   Target size: {self.target_size}")
        logger.info(f"   Adaptive windowing: {self.adaptive_windowing}")
    
    def generate_spectrogram(self,
                           iq_signal: np.ndarray,
                           mcs_name: str = None,
                           window_config: Dict = None,
                           fft_size: int = None) -> np.ndarray:
        """
        Generate optimized spectrogram from I/Q signal.
        
        Args:
            iq_signal: Complex I/Q signal
            mcs_name: MCS identifier for adaptive parameters
            window_config: Custom windowing parameters
            fft_size: Custom FFT size
            
        Returns:
            Normalized spectrogram array
        """
        # Select optimal parameters
        if window_config is None:
            window_config = self._get_optimal_window_config(mcs_name)
        
        if fft_size is None:
            fft_size = self._get_optimal_fft_size(len(iq_signal))
        
        # Generate STFT
        f, t, Zxx = signal.stft(
            iq_signal,
            fs=self.fs,
            window=window_config['window'],
            nperseg=window_config['nperseg'],
            noverlap=window_config['noverlap'],
            nfft=fft_size,
            return_onesided=False,
            boundary=None,
            padded=False
        )
        
        # Shift zero frequency to center
        Zxx_shifted = np.fft.fftshift(Zxx, axes=0)
        
        # Crop to target frequency range
        spectrogram_cropped = self._crop_frequency_range(Zxx_shifted)
        
        # Apply optimal log scaling
        spectrogram_db = self._apply_log_scaling(spectrogram_cropped)
        
        # Energy-preserving normalization
        spectrogram_normalized = self._apply_normalization(spectrogram_db)
        
        # Resize to target dimensions
        final_spectrogram = self._resize_to_target(spectrogram_normalized)
        
        return final_spectrogram
    
    def _get_optimal_window_config(self, mcs_name: str = None) -> Dict:
        """Get optimal windowing configuration for MCS type."""
        
        if not self.adaptive_windowing or mcs_name is None:
            return self.mcs_window_configs['default'].copy()
        
        # Extract modulation type from MCS name
        modulation = 'default'
        if mcs_name:
            for mod_type in ['QPSK', 'QAM16', 'QAM64', 'QAM256']:
                if mod_type in mcs_name:
                    modulation = mod_type
                    break
        
        config = self.mcs_window_configs.get(modulation, 
                                           self.mcs_window_configs['default']).copy()
        
        logger.debug(f"   Window config for {mcs_name}: {config}")
        return config
    
    def _get_optimal_fft_size(self, signal_length: int) -> int:
        """Get optimal FFT size based on signal length."""
        
        # Choose FFT size based on signal characteristics
        if signal_length < 10000:
            return 256
        elif signal_length < 50000:
            return 512
        else:
            return 1024
    
    def _crop_frequency_range(self, Zxx_shifted: np.ndarray) -> np.ndarray:
        """Crop spectrogram to target frequency range."""
        
        target_freq_bins = self.target_size[0]  # Usually 128
        total_freq_bins = Zxx_shifted.shape[0]
        
        # Center crop
        center_idx = total_freq_bins // 2
        half_target = target_freq_bins // 2
        start_freq_idx = center_idx - half_target
        end_freq_idx = center_idx + half_target
        
        # Ensure valid indices
        start_freq_idx = max(0, start_freq_idx)
        end_freq_idx = min(total_freq_bins, end_freq_idx)
        
        cropped = Zxx_shifted[start_freq_idx:end_freq_idx, :]
        
        logger.debug(f"   Frequency crop: {total_freq_bins} -> {cropped.shape[0]} bins")
        return cropped
    
    def _apply_log_scaling(self, spectrogram: np.ndarray) -> np.ndarray:
        """Apply optimal logarithmic scaling."""
        
        spectrogram_mag = np.abs(spectrogram)
        
        if self.log_scale == '10log':
            # 10*log10 - better dynamic range for magnitude
            spectrogram_db = 10 * np.log10(spectrogram_mag + 1e-12)
        elif self.log_scale == '20log':
            # 20*log10 - traditional power scale
            spectrogram_db = 20 * np.log10(spectrogram_mag + 1e-12)
        else:
            raise ValueError(f"Unknown log scale: {self.log_scale}")
        
        logger.debug(f"   Applied {self.log_scale} scaling")
        return spectrogram_db
    
    def _apply_normalization(self, spectrogram_db: np.ndarray) -> np.ndarray:
        """Apply energy-preserving normalization."""
        
        # Use percentile-based normalization to preserve relative differences
        spec_min = np.percentile(spectrogram_db, 5)   # 5th percentile
        spec_max = np.percentile(spectrogram_db, 95)  # 95th percentile
        
        if spec_max > spec_min:
            # Normalize to [0, 1] while preserving relative differences
            normalized = (spectrogram_db - spec_min) / (spec_max - spec_min)
            # Clip to [0, 1] range
            normalized = np.clip(normalized, 0, 1)
        else:
            # Handle edge case of constant values
            normalized = np.zeros_like(spectrogram_db)
        
        logger.debug(f"   Normalization: [{spec_min:.1f}, {spec_max:.1f}] dB -> [0, 1]")
        return normalized
    
    def _resize_to_target(self, spectrogram: np.ndarray) -> np.ndarray:
        """Resize spectrogram to target dimensions."""
        
        current_shape = spectrogram.shape
        target_freq, target_time = self.target_size
        
        # Crop or pad frequency dimension
        if current_shape[0] > target_freq:
            # Crop frequency bins
            start_idx = (current_shape[0] - target_freq) // 2
            freq_cropped = spectrogram[start_idx:start_idx + target_freq, :]
        elif current_shape[0] < target_freq:
            # Pad frequency bins
            pad_freq = target_freq - current_shape[0]
            freq_cropped = np.pad(spectrogram, ((0, pad_freq), (0, 0)), mode='edge')
        else:
            freq_cropped = spectrogram
        
        # Crop or pad time dimension
        if freq_cropped.shape[1] > target_time:
            # Crop time bins
            time_cropped = freq_cropped[:, :target_time]
        elif freq_cropped.shape[1] < target_time:
            # Pad time bins
            pad_time = target_time - freq_cropped.shape[1]
            time_cropped = np.pad(freq_cropped, ((0, 0), (0, pad_time)), mode='edge')
        else:
            time_cropped = freq_cropped
        
        final_shape = time_cropped.shape
        if final_shape != self.target_size:
            logger.warning(f"Size mismatch: {final_shape} != {self.target_size}")
        
        logger.debug(f"   Resized: {current_shape} -> {final_shape}")
        return time_cropped
    
    def generate_batch_spectrograms(self,
                                  iq_signals: List[np.ndarray],
                                  mcs_names: List[str] = None,
                                  show_progress: bool = True) -> np.ndarray:
        """
        Generate spectrograms for a batch of I/Q signals.
        
        Args:
            iq_signals: List of I/Q signals
            mcs_names: List of MCS names (same length as iq_signals)
            show_progress: Show progress information
            
        Returns:
            Batch of spectrograms (N, freq_bins, time_bins)
        """
        if mcs_names is None:
            mcs_names = [None] * len(iq_signals)
        
        if len(iq_signals) != len(mcs_names):
            raise ValueError("iq_signals and mcs_names must have same length")
        
        spectrograms = []
        
        for i, (iq_signal, mcs_name) in enumerate(zip(iq_signals, mcs_names)):
            if show_progress and i % 25 == 0:  # More frequent updates
                progress = (i+1) / len(iq_signals) * 100
                logger.info(f"   Processing {i+1}/{len(iq_signals)} spectrograms ({progress:.1f}%)...")
                if mcs_name:
                    logger.info(f"   Current MCS: {mcs_name}")
            
            try:
                spec = self.generate_spectrogram(iq_signal, mcs_name)
                spectrograms.append(spec)
            except Exception as e:
                logger.warning(f"Failed to generate spectrogram {i}: {e}")
                # Add zero spectrogram as placeholder
                spectrograms.append(np.zeros(self.target_size))
        
        batch_spectrograms = np.array(spectrograms)
        
        logger.info(f"✅ Generated {len(spectrograms)} spectrograms")
        logger.info(f"   Batch shape: {batch_spectrograms.shape}")
        
        return batch_spectrograms
    
    def analyze_spectrogram_quality(self, spectrograms: np.ndarray, 
                                  labels: List[str] = None) -> Dict:
        """
        Analyze quality of generated spectrograms.
        
        Args:
            spectrograms: Batch of spectrograms
            labels: Corresponding MCS labels
            
        Returns:
            Quality metrics dictionary
        """
        logger.info("📊 Analyzing spectrogram quality...")
        
        # Basic statistics
        stats = {
            'shape': spectrograms.shape,
            'mean': np.mean(spectrograms),
            'std': np.std(spectrograms),
            'min': np.min(spectrograms),
            'max': np.max(spectrograms),
            'dynamic_range': np.max(spectrograms) - np.min(spectrograms)
        }
        
        # Per-class statistics if labels provided
        if labels is not None:
            unique_labels = list(set(labels))
            class_stats = {}
            
            for label in unique_labels:
                mask = np.array(labels) == label
                class_spectrograms = spectrograms[mask]
                
                class_stats[label] = {
                    'count': len(class_spectrograms),
                    'mean': np.mean(class_spectrograms),
                    'std': np.std(class_spectrograms),
                    'energy_mean': np.mean(np.sum(class_spectrograms, axis=(1,2)))
                }
            
            stats['per_class'] = class_stats
        
        # Quality indicators
        quality_score = self._calculate_quality_score(spectrograms)
        stats['quality_score'] = quality_score
        
        logger.info(f"   Quality score: {quality_score:.3f}/1.0")
        logger.info(f"   Dynamic range: {stats['dynamic_range']:.3f}")
        
        return stats
    
    def _calculate_quality_score(self, spectrograms: np.ndarray) -> float:
        """Calculate overall quality score for spectrograms."""
        
        # Factors for quality assessment
        scores = []
        
        # 1. Dynamic range (should be close to 1.0)
        dynamic_range = np.max(spectrograms) - np.min(spectrograms)
        range_score = min(dynamic_range, 1.0)
        scores.append(range_score)
        
        # 2. Non-zero content (avoid all-zero spectrograms)
        non_zero_ratio = np.mean(spectrograms > 0.01)
        scores.append(non_zero_ratio)
        
        # 3. Reasonable distribution (not too concentrated)
        hist, _ = np.histogram(spectrograms.flatten(), bins=50)
        hist_normalized = hist / np.sum(hist)
        entropy = -np.sum(hist_normalized * np.log(hist_normalized + 1e-12))
        entropy_score = min(entropy / np.log(50), 1.0)  # Normalize
        scores.append(entropy_score)
        
        # Overall quality score
        quality_score = np.mean(scores)
        
        return quality_score
    
    def visualize_spectrograms(self, spectrograms: np.ndarray,
                             labels: List[str] = None,
                             num_examples: int = 9,
                             save_path: str = None) -> None:
        """
        Visualize example spectrograms.
        
        Args:
            spectrograms: Batch of spectrograms
            labels: Corresponding labels
            num_examples: Number of examples to show
            save_path: Path to save visualization
        """
        if len(spectrograms) == 0:
            logger.warning("No spectrograms to visualize")
            return
        
        # Select examples
        indices = np.linspace(0, len(spectrograms)-1, num_examples, dtype=int)
        
        # Create subplot grid
        rows = int(np.sqrt(num_examples))
        cols = int(np.ceil(num_examples / rows))
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
        if num_examples == 1:
            axes = [axes]
        elif rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i, idx in enumerate(indices):
            ax = axes[i]
            
            # Plot spectrogram
            im = ax.imshow(spectrograms[idx], aspect='auto', origin='lower',
                          cmap='viridis', vmin=0, vmax=1)
            
            # Add title
            if labels is not None and idx < len(labels):
                title = f"{labels[idx]} (#{idx})"
            else:
                title = f"Spectrogram #{idx}"
            ax.set_title(title, fontsize=10)
            
            ax.set_xlabel('Time')
            ax.set_ylabel('Frequency')
            
            # Add colorbar
            plt.colorbar(im, ax=ax, shrink=0.8)
        
        # Hide unused subplots
        for i in range(num_examples, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"📈 Saved visualization: {save_path}")
        
        plt.show()

def main():
    """Example usage of OptimizedSpectrogramEngine."""
    
    logging.basicConfig(level=logging.INFO)
    
    # Initialize engine
    engine = OptimizedSpectrogramEngine(
        log_scale='10log',           # Use 10*log10
        target_size=(128, 128),      # Standard size
        adaptive_windowing=True      # Enable MCS optimization
    )
    
    # Generate example I/Q signals
    np.random.seed(42)
    
    # Simulate different MCS types with different characteristics
    mcs_signals = {
        'QPSK_1/2': (np.random.randn(32768) + 1j * np.random.randn(32768)) * 0.5,
        'QAM16_3/4': (np.random.randn(32768) + 1j * np.random.randn(32768)) * 0.7,
        'QAM64_2/3': (np.random.randn(32768) + 1j * np.random.randn(32768)) * 0.3
    }
    
    # Generate spectrograms
    all_spectrograms = []
    all_labels = []
    
    for mcs_name, iq_signal in mcs_signals.items():
        spec = engine.generate_spectrogram(iq_signal, mcs_name)
        all_spectrograms.append(spec)
        all_labels.append(mcs_name)
    
    spectrograms = np.array(all_spectrograms)
    
    # Analyze quality
    quality_metrics = engine.analyze_spectrogram_quality(spectrograms, all_labels)
    
    print(f"\n🎯 Results:")
    print(f"   Generated {len(spectrograms)} spectrograms")
    print(f"   Shape: {spectrograms.shape}")
    print(f"   Quality score: {quality_metrics['quality_score']:.3f}")
    print(f"   Dynamic range: {quality_metrics['dynamic_range']:.3f}")
    
    # Visualize examples
    engine.visualize_spectrograms(spectrograms, all_labels, 
                                save_path="spectrogram_examples.png")

if __name__ == "__main__":
    main()
