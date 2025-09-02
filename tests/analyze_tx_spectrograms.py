#!/usr/bin/env python3
"""
Current Pipeline TX Signal Spectrogram MCS Separation Analysis
Analysis of pure TX signals before channel and noise application
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy import signal
import sys
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_tx_spectrograms_current_pipeline():
    """Generate TX signal spectrograms using current pipeline approach"""
    
    logger.info("🚀 Current Pipeline TX Signal Spectrogram Analysis")
    
    # Use local DatasetGenerator (copied from new_LWM)
    from core.dataset_generator import DatasetGenerator
    
    # MCS configurations (LTE standard) - fraction format for display
    mcs_configs = [
        ("QPSK", 1/3, "QPSK 1/3", "QPSK_333"),
        ("QPSK", 1/2, "QPSK 1/2", "QPSK_500"),
        ("QPSK", 3/4, "QPSK 3/4", "QPSK_750"),
        ("QAM16", 1/2, "QAM16 1/2", "QAM16_500"),
        ("QAM16", 3/4, "QAM16 3/4", "QAM16_750"),
        ("QAM64", 2/3, "QAM64 2/3", "QAM64_667"),
        ("QAM64", 3/4, "QAM64 3/4", "QAM64_750"),
    ]
    
    # Initialize DatasetGenerator (same as current pipeline)
    dataset_gen = DatasetGenerator(
        output_dir="./temp_tx_analysis",
        cache_dir="./deepmimo_cache"
    )
    
    # Disable normalization (same as current pipeline)
    dataset_gen.normalize_energy = False
    dataset_gen.use_absolute_noise = False
    dataset_gen.apply_pathloss_gain = False
    
    tx_spectrograms = {}
    
    for modulation, code_rate, mcs_display_name, mcs_internal_name in mcs_configs:
        logger.info(f"   🔄 Generating {mcs_display_name} TX spectrograms...")
        
        try:
            # Use ls_data cache system (fast processing)
            from core.signal_generator import SignalGenerator
            
            signal_generator = SignalGenerator()
            signal_generator.set_standard("LTE")
            
            # Use cached channel coding
            signals, labels = signal_generator.generate_mcs_signals(
                mcs_name=mcs_internal_name,  # Use internal format: QPSK_333
                num_signals=1,
                vec_length=100000,  # Sufficient length
                standard="LTE"
            )
            
            if signals and len(signals) > 0:
                long_sequence = signals[0]
            else:
                long_sequence = None
            
            if long_sequence is not None and len(long_sequence) > 0:
                power = np.mean(np.abs(long_sequence)**2)
                logger.info(f"      ✅ Long sequence: {len(long_sequence)} samples, power={power:.6f}")
                
                if power < 1e-6:
                    raise RuntimeError(f"Signal power too low: {power}")
                
                # Extract from various positions in the full signal (improve diversity)
                tx_signal = long_sequence  # Use full sequence
                
                # Generate 100 spectrograms (1552 samples each)
                spectrograms = []
                
                # Fixed seed (use same starting points for all MCS)
                np.random.seed(42)  # Same seed for all MCS
                max_start = len(tx_signal) - 1552
                start_indices = np.random.randint(0, max_start, 100)
                
                logger.info(f"         Start point range: 0 ~ {max_start:,}")
                logger.info(f"         Start point distribution: {np.min(start_indices):,} ~ {np.max(start_indices):,}")
                
                for start_idx in start_indices:
                    # TX signal segment (before channel/noise application)
                    tx_segment = tx_signal[start_idx:start_idx + 1552]
                    
                    # Generate spectrogram (new_LWM method)
                    f, t, Zxx = signal.stft(
                        tx_segment,
                        fs=200e3,  # Changed to 200kHz to match new_LWM default
                        window='hann',
                        nperseg=64,  # Match RX for consistent analysis
                        noverlap=16,  # Match RX for consistent analysis
                        nfft=128,
                        return_onesided=False
                    )
                    
                    # fftshift and power conversion
                    Zxx_shifted = np.fft.fftshift(Zxx, axes=0)
                    power_spec = np.abs(Zxx_shifted)**2
                    spec_db = 10 * np.log10(power_spec + 1e-12)
                    
                    # Extract 32x32 (center frequency bins, all time frames)
                    if spec_db.shape[0] >= 32 and spec_db.shape[1] >= 32:
                        # Extract center frequency bins (same as RX pipeline)
                        freq_bins = spec_db.shape[0]
                        center_start = freq_bins // 2 - 16  # target_size=32, so 32//2=16
                        center_end = center_start + 32
                        spec_32x32 = spec_db[center_start:center_end, :32]  # Use all 32 time frames
                        spectrograms.append(spec_32x32)
                
                tx_spectrograms[mcs_display_name] = np.array(spectrograms)
                logger.info(f"      ✅ {mcs_display_name}: {len(spectrograms)} TX spectrograms generated")
                
                # Power statistics
                if len(spectrograms) > 0:
                    powers = [np.mean(spec) for spec in spectrograms]
                    avg_power = np.mean(powers)
                    std_power = np.std(powers)
                    logger.info(f"         TX Power: {avg_power:.1f} ± {std_power:.1f} dB")
                
            else:
                raise RuntimeError(f"Failed to generate long sequence for {mcs_display_name}")
                
        except Exception as e:
            logger.error(f"      ❌ {mcs_display_name} failed: {e}")
            raise RuntimeError(f"Critical TX generation error for {mcs_display_name}: {e}")
    
    return tx_spectrograms

def plot_tx_separation_analysis(tx_spectrograms):
    """TX signal spectrogram separation analysis"""
    
    logger.info("📊 TX Signal MCS Separation Analysis")
    
    # Prepare data
    all_spectrograms = []
    all_labels = []
    
    for mcs_name, spectrograms in tx_spectrograms.items():
        for spec in spectrograms:
            all_spectrograms.append(spec.flatten())
            all_labels.append(mcs_name)
    
    logger.info(f"   Total: {len(all_spectrograms)} samples, {len(set(all_labels))} MCS types")
    
    # Data preprocessing
    X = np.array(all_spectrograms)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # t-SNE analysis
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_scaled)
    
    # Create plot
    plt.figure(figsize=(15, 10))
    unique_labels = sorted(list(set(all_labels)))
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = np.array(all_labels) == label
        plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                   c=[colors[i]], label=label, alpha=0.8, s=40)
    
    plt.title('t-SNE: Current Pipeline TX Signal MCS Separation\\n(Before Channel/Noise Application, new_LWM Method)', fontsize=16)
    plt.xlabel('tSNE Component 1', fontsize=14)
    plt.ylabel('tSNE Component 2', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('current_pipeline_tx_mcs_separation.png', dpi=300, bbox_inches='tight')
    
    logger.info("📊 TX Separation Plot Saved: current_pipeline_tx_mcs_separation.png")
    
    # Quantitative separation analysis
    from scipy.spatial.distance import pdist
    
    centroids = []
    for label in unique_labels:
        mask = np.array(all_labels) == label
        centroid = np.mean(X_tsne[mask], axis=0)
        centroids.append(centroid)
    
    inter_dist = np.mean(pdist(centroids))
    
    intra_vars = []
    for label in unique_labels:
        mask = np.array(all_labels) == label
        points = X_tsne[mask]
        if len(points) > 1:
            intra_vars.append(np.mean(pdist(points)))
    
    intra_dist = np.mean(intra_vars)
    separation = inter_dist / intra_dist if intra_dist > 0 else 0
    
    logger.info(f"🎯 TX Signal Separation Results:")
    logger.info(f"   Separation Ratio: {separation:.3f}")
    logger.info(f"   Inter-cluster Distance: {inter_dist:.2f}")
    logger.info(f"   Intra-cluster Variance: {intra_dist:.2f}")
    
    if separation > 5.0:
        quality = "Excellent"
        logger.info("   ✅ Excellent TX Separation!")
    elif separation > 3.0:
        quality = "Very Good"
        logger.info("   ✅ Very Good TX Separation!")
    elif separation > 2.0:
        quality = "Good"
        logger.info("   ✅ Good TX Separation")
    else:
        quality = "Poor"
        logger.info("   ❌ TX Separation Needs Improvement")
    
    return separation, quality

def plot_individual_mcs_spectrograms(tx_spectrograms):
    """Visualize individual spectrograms for each MCS"""
    
    logger.info("📊 Individual MCS Spectrogram Visualization")
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, (mcs_name, spectrograms) in enumerate(tx_spectrograms.items()):
        if idx < len(axes):
            # Display first spectrogram
            spec = spectrograms[0]
            
            im = axes[idx].imshow(spec, aspect='auto', origin='lower', cmap='viridis')
            axes[idx].set_title(f'{mcs_name}\\nTX Spectrogram', fontsize=10)
            axes[idx].set_xlabel('Time')
            axes[idx].set_ylabel('Frequency')
            plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
            
            # Display power statistics
            avg_power = np.mean(spec)
            axes[idx].text(0.02, 0.98, f'{avg_power:.1f} dB', 
                          transform=axes[idx].transAxes, 
                          verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Remove empty subplots
    for idx in range(len(tx_spectrograms), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    plt.savefig('tx_mcs_individual_spectrograms.png', dpi=300, bbox_inches='tight')
    logger.info("📊 Individual Spectrograms Saved: tx_mcs_individual_spectrograms.png")

def main():
    """Main function"""
    
    logger.info("🔍 Current Pipeline TX Signal Spectrogram Analysis")
    logger.info("   Analysis of pure TX signal characteristics before channel/noise application")
    
    try:
        # 1. Generate TX signal spectrograms
        tx_spectrograms = generate_tx_spectrograms_current_pipeline()
        
        if not tx_spectrograms:
            raise RuntimeError("No TX spectrograms generated")
        
        # 2. Visualize individual MCS spectrograms
        plot_individual_mcs_spectrograms(tx_spectrograms)
        
        # 3. t-SNE separation analysis
        separation, quality = plot_tx_separation_analysis(tx_spectrograms)
        
        logger.info(f"🎉 TX Signal Analysis Complete!")
        logger.info(f"   Separation: {separation:.3f}")
        logger.info(f"   Quality: {quality}")
        
        if quality in ["Excellent", "Very Good", "Good"]:
            logger.info("   ✅ TX Signal Quality Confirmed")
            logger.info("   → Ready to proceed to channel application stage")
            
            # Next steps guidance
            logger.info("\\n🚀 Next Steps:")
            logger.info("   1. Run current pipeline: python -m core.receiver_pipeline")
            logger.info("   2. Re-analyze separation after channel application")
            logger.info("   3. Final dataset validation")
        else:
            logger.error("   ❌ TX Signal Quality Issues")
            logger.error("   → Signal generation stage needs modification")
            
    except Exception as e:
        logger.error(f"❌ TX Analysis Failed: {e}")
        logger.error("   Pipeline modification required")
        raise

if __name__ == "__main__":
    main()
