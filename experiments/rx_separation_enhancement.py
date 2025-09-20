#!/usr/bin/env python3
"""
RX MCS Separation Enhancement Experiments
수신 신호의 MCS 분리도를 향상시키기 위한 다양한 실험 기법들
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform
from scipy.signal import wiener, butter, filtfilt
from scipy.ndimage import gaussian_filter
import logging
import pickle
import glob
from pathlib import Path
from typing import Dict, List, Tuple
import argparse

from core.paths import get_spectrogram_base_dir

logger = logging.getLogger(__name__)

def load_rx_spectrograms(snr_db=20, speed='static'):
    """Load received spectrograms for analysis"""

    base_path = Path(get_spectrogram_base_dir())
    pattern = str(base_path / "city_1_losangeles/**/SNR20dB/static/**/*6160samples*512FFT*.pkl")
    files = glob.glob(pattern, recursive=True)
    print(f'📁 Base directory: {base_path}')
    print(f'📁 Found {len(files)} received spectrogram files')

    if len(files) == 0:
        print("❌ No received spectrogram files found!")
        return {}, 0

    mcs_data = {}
    total_loaded = 0

    for file_path in files:
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)

            if 'spectrograms' in data and 'configuration' in data:
                spec = data['spectrograms']
                config = data['configuration']

                # Extract MCS name in fraction format
                modulation = config['modulation']
                code_rate = config['code_rate']

                # Convert to fraction format (e.g., "QPSK 1/2")
                if code_rate == 1/3:
                    rate_str = "1/3"
                elif code_rate == 1/2:
                    rate_str = "1/2"
                elif code_rate == 2/3:
                    rate_str = "2/3"
                elif code_rate == 3/4:
                    rate_str = "3/4"
                elif code_rate == 5/6:
                    rate_str = "5/6"
                else:
                    rate_str = f"{code_rate:.3f}"

                mcs_name = f"{modulation} {rate_str}"

                if mcs_name not in mcs_data:
                    mcs_data[mcs_name] = []

                # Add all spectrograms from this file
                for i in range(len(spec)):
                    mcs_data[mcs_name].append(spec[i])
                    total_loaded += 1

                print(f'   ✅ {mcs_name}: {len(spec)} spectrograms from {Path(file_path).name}')

        except Exception as e:
            print(f'   ❌ Error loading {file_path}: {e}')

    if not mcs_data:
        print("❌ No valid spectrogram data loaded!")
        return {}, 0

    print(f'\n📊 Data Summary:')
    print(f'   Total spectrograms: {total_loaded}')
    print(f'   MCS classes: {len(mcs_data)}')
    for mcs_name, spectrograms in mcs_data.items():
        print(f'   {mcs_name}: {len(spectrograms)} samples')

    return mcs_data, total_loaded

def apply_signal_enhancement(spectrogram: np.ndarray, method: str = 'wiener') -> np.ndarray:
    """Apply signal enhancement to improve MCS separation"""

    if method == 'wiener':
        # Wiener filtering for noise reduction
        enhanced = wiener(spectrogram, mysize=3)

    elif method == 'gaussian':
        # Gaussian smoothing
        enhanced = gaussian_filter(spectrogram, sigma=0.5)

    elif method == 'combined':
        # Combined: Wiener + Gaussian + Contrast enhancement
        # Step 1: Wiener filtering
        filtered = wiener(spectrogram, mysize=3)

        # Step 2: Gaussian smoothing
        smoothed = gaussian_filter(filtered, sigma=0.5)

        # Step 3: Contrast enhancement
        enhanced = (smoothed - np.min(smoothed)) / (np.max(smoothed) - np.min(smoothed) + 1e-8)

        # Step 4: Adaptive thresholding
        threshold = np.percentile(enhanced, 10)
        enhanced[enhanced < threshold] = 0

    elif method == 'high_pass':
        # High-pass filtering to emphasize MCS differences
        from scipy.ndimage import sobel
        # Apply edge detection to highlight frequency transitions
        enhanced = np.abs(sobel(spectrogram, axis=0)) + np.abs(sobel(spectrogram, axis=1))
        enhanced = (enhanced - np.min(enhanced)) / (np.max(enhanced) - np.min(enhanced) + 1e-8)

    else:
        enhanced = spectrogram

    return enhanced

def analyze_separation_quality(X_tsne: np.ndarray, labels: List[str]) -> Dict[str, float]:
    """Calculate MCS separation quality metrics"""

    # Calculate pairwise distances
    distances = squareform(pdist(X_tsne))

    # Separate intra-class and inter-class distances
    intra_class_distances = []
    inter_class_distances = []

    for i in range(len(labels)):
        for j in range(i+1, len(labels)):
            if labels[i] == labels[j]:
                intra_class_distances.append(distances[i, j])
            else:
                inter_class_distances.append(distances[i, j])

    # Calculate basic metrics
    intra_mean = np.mean(intra_class_distances) if intra_class_distances else 0
    inter_mean = np.mean(inter_class_distances) if inter_class_distances else 0
    separation_ratio = inter_mean / intra_mean if intra_mean > 0 else 0

    # Calculate per-class metrics
    unique_labels = list(set(labels))
    class_metrics = {}

    for label in unique_labels:
        mask = np.array(labels) == label
        class_points = X_tsne[mask]

        if len(class_points) > 1:
            # Intra-class variance
            class_center = np.mean(class_points, axis=0)
            class_variance = np.mean(np.sum((class_points - class_center)**2, axis=1))

            # Compactness
            class_distances = pdist(class_points)
            compactness = np.mean(class_distances) if len(class_distances) > 0 else 0

            class_metrics[label] = {
                'count': len(class_points),
                'variance': class_variance,
                'compactness': compactness,
                'center': class_center.tolist()
            }

    metrics = {
        'separation_ratio': separation_ratio,
        'intra_class_distance': intra_mean,
        'inter_class_distance': inter_mean,
        'num_classes': len(unique_labels),
        'total_samples': len(labels),
        'class_metrics': class_metrics
    }

    # Quality assessment
    if separation_ratio > 2.0:
        quality = "Excellent"
    elif separation_ratio > 1.5:
        quality = "Good"
    elif separation_ratio > 1.2:
        quality = "Moderate"
    else:
        quality = "Poor"

    metrics['quality_assessment'] = quality

    return metrics

def run_enhancement_experiment(mcs_data: Dict, enhancement_method: str):
    """Run MCS separation analysis with signal enhancement"""

    print(f"\n🔬 Testing Enhancement Method: {enhancement_method.upper()}")
    print("=" * 50)

    # Apply enhancement to all spectrograms
    enhanced_data = {}

    for mcs_name, spectrograms in mcs_data.items():
        enhanced_data[mcs_name] = []
        for spec in spectrograms:
            enhanced_spec = apply_signal_enhancement(spec, enhancement_method)
            enhanced_data[mcs_name].append(enhanced_spec)

    # Prepare data for t-SNE
    all_spectrograms = []
    all_labels = []

    for mcs_name, spectrograms in enhanced_data.items():
        for spec in spectrograms:
            all_spectrograms.append(spec.flatten())
            all_labels.append(mcs_name)

    X = np.array(all_spectrograms)
    labels = np.array(all_labels)

    print(f'   Data shape: {X.shape}')
    print(f'   Labels: {len(set(labels))} unique classes')

    # Standardize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # t-SNE analysis
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X)//4))
    X_tsne = tsne.fit_transform(X_scaled)

    # Calculate separation metrics
    metrics = analyze_separation_quality(X_tsne, labels)

    # Plot results
    plt.figure(figsize=(15, 10))
    unique_labels = sorted(list(set(labels)))
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   c=[colors[i]], label=label, alpha=0.7, s=50)

    plt.title(f'Enhanced MCS Separation: {enhancement_method.upper()}\\n(SNR 20dB, Static, After {enhancement_method} Processing)')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'experiments/results/{enhancement_method}_separation.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f'\n🎯 {enhancement_method.upper()} Results:')
    print(f'   Separation Ratio: {metrics["separation_ratio"]:.3f}')
    print(f'   Inter-class Distance: {metrics["inter_class_distance"]:.3f}')
    print(f'   Intra-class Distance: {metrics["intra_class_distance"]:.3f}')
    print(f'   Quality: {metrics["quality_assessment"]}')

    return metrics

def compare_methods(mcs_data: Dict):
    """Compare different enhancement methods"""

    methods = ['original', 'wiener', 'gaussian', 'combined', 'high_pass']
    results = {}

    print("\n🔬 Comparing MCS Separation Enhancement Methods")
    print("=" * 60)

    for method in methods:
        if method == 'original':
            # Original data without enhancement
            results[method] = run_enhancement_experiment(mcs_data, 'none')
        else:
            results[method] = run_enhancement_experiment(mcs_data, method)

    # Create comparison plot
    method_names = list(results.keys())
    separation_ratios = [results[m]['separation_ratio'] for m in method_names]

    plt.figure(figsize=(12, 6))

    bars = plt.bar(method_names, separation_ratios,
                   color=['red' if r < 1.5 else 'orange' if r < 2.0 else 'green'
                         for r in separation_ratios])

    plt.title('MCS Separation Enhancement Methods Comparison', fontsize=16, fontweight='bold')
    plt.ylabel('Separation Ratio', fontsize=14)
    plt.xlabel('Enhancement Method', fontsize=14)

    # Add value labels on bars
    for bar, ratio in zip(bars, separation_ratios):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{ratio:.3f}', ha='center', va='bottom', fontweight='bold')

    # Add quality thresholds
    plt.axhline(y=2.0, color='green', linestyle='--', alpha=0.7, label='Excellent (>2.0)')
    plt.axhline(y=1.5, color='orange', linestyle='--', alpha=0.7, label='Good (>1.5)')
    plt.axhline(y=1.2, color='red', linestyle='--', alpha=0.7, label='Moderate (>1.2)')

    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig('experiments/results/method_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Print summary
    print(f"\n📊 Enhancement Methods Summary:")
    print(f"{'Method':<12} {'Separation':<10} {'Quality':<10}")
    print("-" * 35)

    for method, metrics in results.items():
        print(f"{method:<12} {metrics['separation_ratio']:<10.3f} {metrics['quality_assessment']:<10}")

    best_method = max(results.items(), key=lambda x: x[1]['separation_ratio'])
    print(f"\n🏆 Best Method: {best_method[0].upper()} (Ratio: {best_method[1]['separation_ratio']:.3f})")

    return results

def main():
    """Main experiment runner"""

    parser = argparse.ArgumentParser(description="RX MCS Separation Enhancement Experiments")
    parser.add_argument("--method", type=str, choices=['original', 'wiener', 'gaussian', 'combined', 'high_pass', 'compare'],
                       default='compare', help="Enhancement method to test")
    parser.add_argument("--snr", type=int, default=20, help="SNR level to analyze")

    args = parser.parse_args()

    # Create experiments directory
    import os
    os.makedirs('experiments/results', exist_ok=True)

    print("🔬 RX MCS Separation Enhancement Experiments")
    print("=" * 50)

    # Load data
    mcs_data, total_samples = load_rx_spectrograms(snr_db=args.snr)

    if not mcs_data:
        print("❌ No data available for experiments")
        return

    # Run experiments
    if args.method == 'compare':
        results = compare_methods(mcs_data)
    else:
        results = run_enhancement_experiment(mcs_data, args.method)

    print("\n✅ Experiments completed!")
    print("   Results saved in experiments/results/")

if __name__ == "__main__":
    main()
