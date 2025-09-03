#!/usr/bin/env python3
"""
MCS Separation Validation Tool

Validates MCS separation quality using t-SNE and quantitative metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform
import logging
from typing import List, Dict, Tuple, Optional
import argparse
import pickle
import glob
from pathlib import Path

logger = logging.getLogger(__name__)

def load_latest_spectrograms(snr_db=20, speed='static', size='128x128'):
    """Load latest received spectrograms from pipeline output"""
    
    print(f"📁 Loading received spectrograms: SNR={snr_db}dB, {speed}, {size}")
    
    # Determine pattern based on size
    if size == '32x32':
        pattern = f'spectrograms/**/SNR{snr_db}dB/{speed}/**/*1552samples*128FFT*.pkl'
    else:  # 128x128
        pattern = f'spectrograms/**/SNR{snr_db}dB/{speed}/**/*6160samples*512FFT*.pkl'
    
    all_files = glob.glob(pattern, recursive=True)
    
    # Filter by timestamp
    recent_files = []
    for file_path in all_files:
        if min_timestamp in file_path:
            recent_files.append(file_path)
    
    print(f"   Found {len(recent_files)} recent files")
    
    mcs_data = {}
    
    for file_path in recent_files:
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            if 'spectrograms' in data:
                spec_array = data['spectrograms']
                config = data.get('configuration', {})
                
                # Extract MCS info
                modulation = config.get('modulation', 'Unknown')
                code_rate = config.get('code_rate', 0)
                mcs_name = f"{modulation} Rate {code_rate:.3f}"
                
                # Only use 32x32 spectrograms
                if spec_array.shape[1] == 32 and spec_array.shape[2] == 32:
                    if mcs_name not in mcs_data:
                        mcs_data[mcs_name] = []
                    
                    # Add all samples
                    for i in range(spec_array.shape[0]):
                        mcs_data[mcs_name].append(spec_array[i].flatten())
                    
                    print(f"   {mcs_name}: +{spec_array.shape[0]} samples")
                
        except Exception as e:
            print(f"   Error loading {file_path}: {e}")
    
    # Prepare data
    all_spectrograms = []
    all_labels = []
    mcs_names = sorted(mcs_data.keys())
    
    print(f"\n📊 Final dataset:")
    for i, mcs_name in enumerate(mcs_names):
        samples = mcs_data[mcs_name][:1000]  # Max 1000 per class
        print(f"   {i}: {mcs_name} ({len(samples)} samples)")
        
        all_spectrograms.extend(samples)
        all_labels.extend([mcs_name] * len(samples))
    
    return np.array(all_spectrograms), all_labels, mcs_names

def validate_mcs_separation(spectrograms: np.ndarray, 
                          labels: List[str],
                          save_plot: str = None,
                          perplexity: int = None,
                          random_state: int = 42) -> Dict[str, float]:
    """
    Validate MCS separation quality using t-SNE analysis.
    
    Args:
        spectrograms: Array of spectrograms (N, freq, time) or (N, features)
        labels: List of MCS labels
        save_plot: Path to save t-SNE plot
        perplexity: t-SNE perplexity parameter
        random_state: Random seed for reproducibility
        
    Returns:
        Dictionary with separation metrics
    """
    
    logger.info(f"🔬 Validating MCS separation for {len(spectrograms)} samples")
    
    # Flatten spectrograms if needed
    if len(spectrograms.shape) > 2:
        X = spectrograms.reshape(spectrograms.shape[0], -1)
    else:
        X = spectrograms
    
    logger.info(f"   Input shape: {X.shape}")
    logger.info(f"   Unique labels: {len(set(labels))}")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Set perplexity based on data size
    if perplexity is None:
        perplexity = min(30, max(5, len(X) // 10))
    
    logger.info(f"   Using perplexity: {perplexity}")
    
    # Perform t-SNE
    logger.info("   Running t-SNE...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=1000,
        random_state=random_state,
        verbose=0
    )
    
    X_tsne = tsne.fit_transform(X_scaled)
    logger.info("   t-SNE completed")
    
    # Calculate separation metrics
    metrics = calculate_separation_metrics(X_tsne, labels)
    
    # Create visualization
    if save_plot or True:  # Always create plot
        plot_path = create_tsne_plot(X_tsne, labels, save_plot, metrics)
        metrics['plot_path'] = plot_path
    
    return metrics

def calculate_separation_metrics(tsne_results: np.ndarray, 
                               labels: List[str]) -> Dict[str, float]:
    """
    Calculate quantitative separation metrics.
    
    Args:
        tsne_results: t-SNE coordinates (N, 2)
        labels: MCS labels
        
    Returns:
        Dictionary with separation metrics
    """
    
    logger.info("📊 Calculating separation metrics...")
    
    # Calculate pairwise distances
    distances = squareform(pdist(tsne_results))
    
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
        class_points = tsne_results[mask]
        
        if len(class_points) > 1:
            # Intra-class variance
            class_center = np.mean(class_points, axis=0)
            class_variance = np.mean(np.sum((class_points - class_center)**2, axis=1))
            
            # Compactness (smaller is better)
            class_distances = pdist(class_points)
            compactness = np.mean(class_distances) if len(class_distances) > 0 else 0
            
            class_metrics[label] = {
                'count': len(class_points),
                'variance': class_variance,
                'compactness': compactness,
                'center': class_center.tolist()
            }
    
    # Overall metrics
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
    
    logger.info(f"   Separation ratio: {separation_ratio:.3f}")
    logger.info(f"   Quality: {quality}")
    
    return metrics

def create_tsne_plot(tsne_results: np.ndarray,
                    labels: List[str], 
                    save_path: str = None,
                    metrics: Dict = None) -> str:
    """
    Create t-SNE visualization plot.
    
    Args:
        tsne_results: t-SNE coordinates
        labels: MCS labels
        save_path: Path to save plot
        metrics: Separation metrics to display
        
    Returns:
        Path where plot was saved
    """
    
    unique_labels = list(set(labels))
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
    
    plt.figure(figsize=(12, 8))
    
    # Plot each class
    for i, label in enumerate(unique_labels):
        mask = np.array(labels) == label
        plt.scatter(tsne_results[mask, 0], tsne_results[mask, 1],
                   c=[colors[i]], label=label, alpha=0.7, s=50)
    
    # Formatting
    separation_ratio = metrics.get('separation_ratio', 0) if metrics else 0
    quality = metrics.get('quality_assessment', 'Unknown') if metrics else 'Unknown'
    
    plt.title(f't-SNE: MCS Separation Validation\n'
             f'Separation Ratio: {separation_ratio:.3f} ({quality})',
             fontsize=16, fontweight='bold', pad=20)
    
    plt.xlabel('t-SNE Component 1', fontsize=14)
    plt.ylabel('t-SNE Component 2', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Add metrics text box
    if metrics:
        textstr = f"Samples: {metrics.get('total_samples', 0)}\n"
        textstr += f"Classes: {metrics.get('num_classes', 0)}\n"
        textstr += f"Intra-class: {metrics.get('intra_class_distance', 0):.2f}\n"
        textstr += f"Inter-class: {metrics.get('inter_class_distance', 0):.2f}"
        
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        plt.gca().text(0.02, 0.98, textstr, transform=plt.gca().transAxes,
                      fontsize=10, verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    # Save plot
    if save_path is None:
        save_path = "mcs_separation_validation.png"
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info(f"📈 Saved t-SNE plot: {save_path}")
    
    plt.show()
    
    return save_path

def compare_separation_methods(spectrograms_dict: Dict[str, np.ndarray],
                             labels_dict: Dict[str, List[str]],
                             method_names: List[str] = None) -> Dict:
    """
    Compare MCS separation across different methods/pipelines.
    
    Args:
        spectrograms_dict: Dictionary mapping method names to spectrogram arrays
        labels_dict: Dictionary mapping method names to label lists
        method_names: Optional custom method names
        
    Returns:
        Comparison results
    """
    
    if method_names is None:
        method_names = list(spectrograms_dict.keys())
    
    logger.info(f"🔬 Comparing {len(method_names)} methods")
    
    comparison_results = {}
    
    # Validate each method
    for method_name in method_names:
        if method_name not in spectrograms_dict or method_name not in labels_dict:
            logger.warning(f"Missing data for method: {method_name}")
            continue
        
        logger.info(f"   Validating {method_name}...")
        
        spectrograms = spectrograms_dict[method_name]
        labels = labels_dict[method_name]
        
        metrics = validate_mcs_separation(
            spectrograms, labels,
            save_plot=f"separation_{method_name.lower().replace(' ', '_')}.png"
        )
        
        comparison_results[method_name] = metrics
    
    # Create comparison plot
    create_comparison_plot(comparison_results)
    
    return comparison_results

def create_comparison_plot(results: Dict[str, Dict]) -> None:
    """Create comparison plot across methods."""
    
    methods = list(results.keys())
    separation_ratios = [results[m].get('separation_ratio', 0) for m in methods]
    
    plt.figure(figsize=(10, 6))
    
    bars = plt.bar(methods, separation_ratios, 
                   color=['red' if r < 1.5 else 'orange' if r < 2.0 else 'green' 
                         for r in separation_ratios])
    
    plt.title('MCS Separation Comparison Across Methods', 
              fontsize=16, fontweight='bold')
    plt.ylabel('Separation Ratio', fontsize=14)
    plt.xlabel('Method', fontsize=14)
    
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
    plt.tight_layout()
    
    save_path = "method_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info(f"📊 Saved comparison plot: {save_path}")
    
    plt.show()

def main():
    """Command line interface for validation tool."""
    
    parser = argparse.ArgumentParser(description="Validate MCS separation quality")
    parser.add_argument("--spectrograms", type=str, required=True,
                       help="Path to spectrogram data (.npy)")
    parser.add_argument("--labels", type=str, required=True,
                       help="Path to labels (.txt or .npy)")
    parser.add_argument("--output", type=str, default="validation_results.png",
                       help="Output plot path")
    parser.add_argument("--perplexity", type=int, default=None,
                       help="t-SNE perplexity parameter")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format='%(levelname)s: %(message)s')
    
    try:
        # Load data
        logger.info(f"Loading spectrograms from {args.spectrograms}")
        spectrograms = np.load(args.spectrograms)
        
        logger.info(f"Loading labels from {args.labels}")
        if args.labels.endswith('.npy'):
            labels = np.load(args.labels).tolist()
        else:
            with open(args.labels, 'r') as f:
                labels = [line.strip() for line in f]
        
        # Validate separation
        metrics = validate_mcs_separation(
            spectrograms, labels, 
            save_plot=args.output,
            perplexity=args.perplexity
        )
        
        # Print results
        print("\n" + "="*50)
        print("MCS SEPARATION VALIDATION RESULTS")
        print("="*50)
        print(f"Separation Ratio: {metrics['separation_ratio']:.3f}")
        print(f"Quality Assessment: {metrics['quality_assessment']}")
        print(f"Intra-class Distance: {metrics['intra_class_distance']:.3f}")
        print(f"Inter-class Distance: {metrics['inter_class_distance']:.3f}")
        print(f"Number of Classes: {metrics['num_classes']}")
        print(f"Total Samples: {metrics['total_samples']}")
        print(f"Plot saved: {args.output}")
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        return 1
    
    return 0

def load_standard_separated_data(pattern=None, city_name=None):
    """Load and separate spectrograms by communication standard (WiFi, LTE, 5G)"""

    # Set default pattern if not provided
    if pattern is None:
        if city_name is not None:
            pattern = f'spectrograms/{city_name}/**/SNR20dB/static/**/*6160samples*512FFT*.pkl'
        else:
            pattern = 'spectrograms/**/SNR20dB/static/**/*6160samples*512FFT*.pkl'

    files = glob.glob(pattern, recursive=True)
    print(f'📁 Found {len(files)} received spectrogram files')

    if len(files) == 0:
        print("❌ No received spectrogram files found!")
        return {}, 0

    # Separate data by standard
    standard_data = {
        'WiFi': {},
        'LTE': {},
        '5G': {}
    }

    total_loaded = 0

    for file_path in files:
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)

            if 'spectrograms' in data and 'configuration' in data:
                spec = data['spectrograms']
                config = data['configuration']

                # Extract standard from file path or config
                standard = 'Unknown'
                if 'standard' in config:
                    standard = config['standard']
                elif 'WiFi' in file_path:
                    standard = 'WiFi'
                elif 'LTE' in file_path:
                    standard = 'LTE'
                elif '5G' in file_path:
                    standard = '5G'

                # Skip if unknown standard
                if standard not in standard_data:
                    continue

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

                                # Create combined label with standard + MCS
                combined_mcs_name = f"{standard}_{modulation}_{rate_str}"

                mcs_name = f"{modulation} {rate_str}"

                if mcs_name not in standard_data[standard]:
                    standard_data[standard][mcs_name] = []

                # Also store combined labels for all data
                if 'combined_labels' not in standard_data[standard]:
                    standard_data[standard]['combined_labels'] = {}

                if combined_mcs_name not in standard_data[standard]['combined_labels']:
                    standard_data[standard]['combined_labels'][combined_mcs_name] = []

                # Add all spectrograms from this file
                for i in range(len(spec)):
                    standard_data[standard][mcs_name].append(spec[i])
                    standard_data[standard]['combined_labels'][combined_mcs_name].append(spec[i])
                    total_loaded += 1

                print(f'   ✅ [{standard}] {mcs_name}: {len(spec)} spectrograms from {Path(file_path).name}')

        except Exception as e:
            print(f'   ❌ Error loading {file_path}: {e}')

    # Filter out empty standards
    filtered_data = {std: data for std, data in standard_data.items() if data}

    if not filtered_data:
        print("❌ No valid spectrogram data loaded!")
        return {}, 0

    return filtered_data, total_loaded

def analyze_received_spectrograms(city_name=None):
    """Analyze received spectrograms from specified city SNR 20dB static"""

    if city_name:
        print(f"🔬 Received Spectrograms MCS Separation Analysis - {city_name}")
        print("=" * (50 + len(city_name)))
    else:
        print("🔬 Received Spectrograms MCS Separation Analysis - All Cities")
        print("=" * 60)

    # Load and separate data by standard
    standard_data, total_loaded = load_standard_separated_data(city_name=city_name)

    if not standard_data:
        return

    print(f'\n📊 Loaded Data Summary:')
    print(f'   Total spectrograms: {total_loaded}')
    print(f'   Standards: {list(standard_data.keys())}')

    # Count total unique MCS classes
    all_mcs_names = set()
    for std_data in standard_data.values():
        for mcs_name in std_data.keys():
            if mcs_name != 'combined_labels':
                all_mcs_names.add(mcs_name)
    total_unique_mcs = len(all_mcs_names)

    print(f'   Total unique MCS classes: {total_unique_mcs}')

    for standard, mcs_data in standard_data.items():
        # Count MCS classes (excluding combined_labels)
        mcs_classes = [k for k in mcs_data.keys() if k != 'combined_labels']
        print(f'   {standard}: {len(mcs_classes)} MCS classes')
        for mcs_name, spectrograms in mcs_data.items():
            if mcs_name != 'combined_labels':
                print(f'     - {mcs_name}: {len(spectrograms)} samples')

        # Show combined labels if available
        if 'combined_labels' in mcs_data:
            print(f'     → Combined 22-class labels: {len(mcs_data["combined_labels"])} classes')

    # Combine all data for overall analysis
    all_mcs_data = {}
    combined_22class_data = {}

    for std_data in standard_data.values():
        # Combine MCS data (original format)
        for mcs_name, specs in std_data.items():
            if mcs_name != 'combined_labels':  # Skip combined_labels
                if mcs_name not in all_mcs_data:
                    all_mcs_data[mcs_name] = []
                all_mcs_data[mcs_name].extend(specs)

        # Combine 22-class data (standard + MCS format)
        if 'combined_labels' in std_data:
            for combined_name, specs in std_data['combined_labels'].items():
                combined_22class_data[combined_name] = specs

    # Show final 22-class combined data summary
    if combined_22class_data:
        print(f'   Final 22-class combined data: {len(combined_22class_data)} unique classes')
        print(f'   Sample 22-class labels: {list(combined_22class_data.keys())[:3]}...')

    # Create 2x2 subplot visualization
    create_standard_separation_plot(standard_data, all_mcs_data, combined_22class_data)

    # Perform overall t-SNE analysis
    print(f'\n🔬 Performing Overall t-SNE MCS Separation Analysis...')

    # Prepare data for t-SNE
    all_spectrograms = []
    all_labels = []

    for mcs_name, spectrograms in all_mcs_data.items():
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
    metrics = calculate_separation_metrics(X_tsne, labels)

    print(f'\n🎯 Overall MCS Separation Results:')
    print(f'   Separation Ratio: {metrics["separation_ratio"]:.3f}')
    print(f'   Inter-class Distance: {metrics["inter_class_distance"]:.3f}')
    print(f'   Intra-class Distance: {metrics["intra_class_distance"]:.3f}')

    separation_ratio = metrics["separation_ratio"]

    if separation_ratio > 2.0:
        print('   ✅ Excellent separation after channel effects!')
    elif separation_ratio > 1.5:
        print('   ✅ Good separation maintained through channels')
    else:
        print('   ⚠️ Channel effects degraded MCS separation')

    return separation_ratio

def create_standard_separation_plot(standard_data, all_mcs_data, combined_22class_data=None):
    """Create 2x2 subplot visualization for standard-separated MCS analysis"""

    print(f'\n📊 Creating 2x2 Standard Separation Visualization...')

    # Create 2x2 subplot figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Standard-Separated MCS Separation Analysis\n(SNR 20dB, Static, After Channel Effects)',
                 fontsize=16, fontweight='bold', y=0.98)

    # Define subplot positions
    standards = ['WiFi', '5G', 'LTE', 'Combined']
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for i, (standard, pos) in enumerate(zip(standards, positions)):
        ax = axes[pos]

        if standard == 'Combined':
            # Use 22-class combined data if available, otherwise fall back to all_mcs_data
            if combined_22class_data:
                plot_data = combined_22class_data
                title = f'Combined (22 Classes)'
            else:
                plot_data = all_mcs_data
                title = f'Combined (All {len(plot_data)} MCS)'
        else:
            # Use standard-specific data (exclude combined_labels)
            if standard in standard_data and standard_data[standard]:
                plot_data = {k: v for k, v in standard_data[standard].items() if k != 'combined_labels'}
                mcs_count = len([k for k in plot_data.keys() if k != 'combined_labels'])
                title = f'{standard} ({mcs_count} MCS)'
            else:
                # Empty subplot for missing standard
                ax.text(0.5, 0.5, f'{standard}\n(No Data)',
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=12, color='gray')
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.grid(True, alpha=0.3)
                continue

        # Prepare data for this subplot
        subplot_spectrograms = []
        subplot_labels = []

        for mcs_name, spectrograms in plot_data.items():
            # Limit samples per class for better visualization
            max_samples = 500
            selected_specs = spectrograms[:max_samples]

            for spec in selected_specs:
                subplot_spectrograms.append(spec.flatten())
                subplot_labels.append(mcs_name)

        if not subplot_spectrograms:
            ax.text(0.5, 0.5, f'{standard}\n(No Valid Data)',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, color='red')
            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            continue

        X = np.array(subplot_spectrograms)
        labels = np.array(subplot_labels)

        # Standardize data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # t-SNE for this subplot (use smaller perplexity for speed)
        perplexity = min(20, max(5, len(X) // 10))
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=500)
        X_tsne = tsne.fit_transform(X_scaled)

        # Plot data points with distinct colors for up to 22 classes
        unique_labels = sorted(list(set(labels)))

        # Create distinct colors for up to 22 classes by combining multiple colormaps
        if len(unique_labels) <= 10:
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        elif len(unique_labels) <= 12:
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        elif len(unique_labels) <= 22:
            # Use nipy_spectral for 22 distinct colors
            colors = plt.cm.nipy_spectral(np.linspace(0, 1, len(unique_labels)))
        else:
            # For more than 22 classes, use a very large colormap
            colors = plt.cm.gist_ncar(np.linspace(0, 1, len(unique_labels)))

        for j, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                      c=[colors[j]], label=label, alpha=0.7, s=30)

        # Calculate quick separation metrics
        metrics = calculate_separation_metrics(X_tsne, labels)
        separation_ratio = metrics["separation_ratio"]

        # Set title with metrics
        quality_color = 'green' if separation_ratio > 2.0 else 'orange' if separation_ratio > 1.5 else 'red'
        ax.set_title(f'{title}\nSeparation Ratio: {separation_ratio:.2f}',
                    fontsize=11, fontweight='bold', color=quality_color)

        ax.set_xlabel('t-SNE 1', fontsize=10)
        ax.set_ylabel('t-SNE 2', fontsize=10)
        ax.grid(True, alpha=0.3)

        # Add legend for each subplot
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=6)

    # Add explanation text
    explanation = "Separation Ratio = Inter-class Distance / Intra-class Distance"

    fig.text(0.5, 0.02, explanation, ha='center', fontsize=9,
             style='italic', bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8))

    # Adjust layout and save
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, right=0.85, hspace=0.3, wspace=0.3, bottom=0.15)

    # Save plot
    output_file = 'standard_separated_mcs_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f'📈 Saved 2x2 standard separation plot: {output_file}')

    plt.show()

def analyze_128x128_data():
    """Analyze 128x128 high resolution spectrograms"""
    print("🔬 128x128 High Resolution MCS Analysis")
    print("=" * 45)
    
    # SNR 20dB static 128x128 files
    files = glob.glob('spectrograms/**/SNR20dB/static/**/spectrogram_4128samples_512FFT.pkl', recursive=True)
    print(f'SNR 20dB static 128x128 files: {len(files)} files')

    mcs_data = {}
    for file_path in files:
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            if 'spectrograms' in data and 'configuration' in data:
                spec = data['spectrograms']
                config = data['configuration']
                
                # Check 128x128 spectrograms
                if spec.shape[1] == 128 and spec.shape[2] == 128:
                    mcs_name = f"{config['modulation']} Rate {config['code_rate']:.3f}"
                    
                    if mcs_name not in mcs_data:
                        mcs_data[mcs_name] = []
                    
                    # 모든 샘플 추가
                    for i in range(spec.shape[0]):
                        mcs_data[mcs_name].append(spec[i].flatten())
                    
                    print(f'  {mcs_name}: +{spec.shape[0]}개 (128x128)')
                    
        except Exception as e:
            continue

    if len(mcs_data) >= 3:
        # t-SNE 실행
        all_specs = []
        all_labels = []
        mcs_names = sorted(mcs_data.keys())
        
        min_samples = min(len(samples) for samples in mcs_data.values())
        samples_per_class = min(min_samples, 1000)
        
        print(f'\n📋 128x128 t-SNE 데이터셋 (각 클래스별 {samples_per_class}개):')
        for i, mcs in enumerate(mcs_names):
            samples = mcs_data[mcs][:samples_per_class]
            print(f'  {i}: {mcs} ({len(samples)}개)')
            
            all_specs.extend(samples)
            all_labels.extend([i] * len(samples))
        
        print(f'\n🔬 128x128 t-SNE: {len(all_specs)}개 샘플, 16,384 features')
        
        # t-SNE
        scaler = StandardScaler()
        specs_scaled = scaler.fit_transform(np.array(all_specs))
        
        tsne = TSNE(n_components=2, perplexity=min(50, len(all_specs)//4), random_state=42, verbose=1)
        tsne_results = tsne.fit_transform(specs_scaled)
        
        # Plot
        plt.figure(figsize=(14, 10))
        colors = plt.cm.Set1(np.linspace(0, 1, len(mcs_names)))
        
        for i, mcs in enumerate(mcs_names):
            mask = np.array(all_labels) == i
            if np.any(mask):
                plt.scatter(tsne_results[mask, 0], tsne_results[mask, 1], 
                           c=[colors[i]], label=mcs, alpha=0.7, s=15)
        
        plt.title('MCS Separation (128x128 High Resolution)\nSNR=20dB, Static, 16384 features', 
                  fontsize=14, fontweight='bold')
        plt.xlabel('t-SNE Component 1', fontsize=12)
        plt.ylabel('t-SNE Component 2', fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('mcs_128x128_analysis.png', dpi=300, bbox_inches='tight')
        print('📊 Saved: mcs_128x128_analysis.png')
        
        # QAM64 분리도 분석
        qam64_indices = [i for i, mcs in enumerate(mcs_names) if 'QAM64' in mcs]
        if len(qam64_indices) == 2:
            idx1, idx2 = qam64_indices
            mask1 = np.array(all_labels) == idx1
            mask2 = np.array(all_labels) == idx2
            
            points1 = tsne_results[mask1]
            points2 = tsne_results[mask2]
            
            center1 = np.mean(points1, axis=0)
            center2 = np.mean(points2, axis=0)
            
            inter_dist = np.linalg.norm(center1 - center2)
            intra1 = np.mean([np.linalg.norm(p - center1) for p in points1[:100]])
            intra2 = np.mean([np.linalg.norm(p - center2) for p in points2[:100]])
            avg_intra = (intra1 + intra2) / 2
            
            separation = inter_dist / avg_intra if avg_intra > 0 else 0
            
            print(f'\n🔍 QAM64 분리도 (128x128):')
            print(f'  {mcs_names[idx1]} vs {mcs_names[idx2]}')
            print(f'  분리 비율: {separation:.3f}')
            
            if separation > 1.5:
                print('  ✅ QAM64 분리 양호')
            else:
                print('  ❌ QAM64 분리 불량 - 전역 고정 시작점 문제')
        
        plt.show()
    else:
        print(f'❌ 데이터 부족: {len(mcs_data)}개 클래스')

def analyze_25overlap_data():
    """Analyze 25% overlap data (win64_ovlp16)"""
    print("🔬 25% Window Overlap MCS Analysis")
    print("=" * 40)
    
    # 25% 겹침 파일들
    files = glob.glob('spectrograms/**/win64_ovlp16/**/spectrogram_1552samples_128FFT.pkl', recursive=True)
    print(f'25% 겹침 파일들: {len(files)}개')

    mcs_data = {}
    for file_path in files:
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            if 'spectrograms' in data and 'configuration' in data:
                spec = data['spectrograms']
                config = data['configuration']
                
                if spec.shape[1] == 32 and spec.shape[2] == 32:
                    mcs_name = f"{config['modulation']} Rate {config['code_rate']:.3f}"
                    
                    if mcs_name not in mcs_data:
                        mcs_data[mcs_name] = []
                    
                    # 처음 500개 샘플 사용
                    for i in range(min(500, spec.shape[0])):
                        mcs_data[mcs_name].append(spec[i].flatten())
                    
        except Exception as e:
            continue

    if len(mcs_data) >= 3:
        print(f'\n📊 25% 겹침 MCS 데이터:')
        for mcs, samples in sorted(mcs_data.items()):
            print(f'  {mcs}: {len(samples)}개')
        
        # t-SNE 실행
        all_specs = []
        all_labels = []
        mcs_names = sorted(mcs_data.keys())
        
        for i, mcs in enumerate(mcs_names):
            samples = mcs_data[mcs]
            all_specs.extend(samples)
            all_labels.extend([i] * len(samples))
        
        print(f'\n🔬 25% 겹침 t-SNE: {len(all_specs)}개 샘플')
        
        # Run t-SNE validation
        results = validate_mcs_separation(
            spectrograms=np.array(all_specs),
            labels=[mcs_names[label] for label in all_labels],
            save_plot="mcs_25overlap_validation.png",
            perplexity=min(50, len(all_specs)//4)
        )
        
        print(f'\n🎯 25% 겹침 분리도 결과:')
        for metric, value in results.items():
            print(f'  {metric}: {value:.3f}')
        
        # QAM64 특별 분석
        qam64_indices = [i for i, mcs in enumerate(mcs_names) if 'QAM64' in mcs]
        if len(qam64_indices) == 2:
            print(f'\n🔍 QAM64 분리 분석:')
            print(f'  클래스 1: {mcs_names[qam64_indices[0]]}')
            print(f'  클래스 2: {mcs_names[qam64_indices[1]]}')
            print('  → 25% 겹침으로 분리도 개선 여부 확인 완료')
    else:
        print(f'❌ 데이터 부족: {len(mcs_data)}개 클래스')

def analyze_latest_data():
    """Analyze latest pipeline data with t-SNE"""
    print("🔬 Latest MCS Separation Analysis")
    print("=" * 40)
    
    # Load latest data
    spectrograms, labels, mcs_names = load_latest_spectrograms()
    
    if len(spectrograms) == 0:
        print("❌ No recent spectrograms found")
        return
    
    # Run t-SNE validation
    results = validate_mcs_separation(
        spectrograms=spectrograms,
        labels=labels,
        save_plot="latest_mcs_separation.png",
        perplexity=50
    )
    
    print(f"\n🎯 Results:")
    for metric, value in results.items():
        print(f"   {metric}: {value:.3f}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "received":
            # Check if city name is provided
            city_name = sys.argv[2] if len(sys.argv) > 2 else None
            analyze_received_spectrograms(city_name=city_name)
        elif sys.argv[1] == "latest":
            analyze_latest_data()
        elif sys.argv[1] == "128x128":
            analyze_128x128_data()
        elif sys.argv[1] == "25overlap":
            analyze_25overlap_data()
        elif sys.argv[1] == "--help" or sys.argv[1] == "-h":
            print("Usage:")
            print("  python validate_separation.py received                   # Analyze all cities received spectrograms")
            print("  python validate_separation.py received city_0_newyork   # Analyze specific city spectrograms")
            print("  python validate_separation.py 25overlap                  # Analyze 25% overlap data")
            print("  python validate_separation.py 128x128                    # Analyze 128x128 data")
            print("  python validate_separation.py latest                     # Analyze latest data")
            print("  python validate_separation.py [options]                  # Original CLI mode")
        else:
            # Original argparse mode
            exit(main())
    else:
        # Default: show available analysis options
        print("🔬 MCS Separation Analysis Tool")
        print("=" * 35)
        print("Available analysis options:")
        print("  python validate_separation.py received                   # 🎯 Analyze all cities received spectrograms")
        print("  python validate_separation.py received city_0_newyork   # 🎯 Analyze specific city spectrograms")
        print("  python validate_separation.py 25overlap                  # 25% window overlap analysis")
        print("  python validate_separation.py 128x128                    # High resolution analysis")
        print("  python validate_separation.py latest                     # Latest data analysis")
        print()
        print("Or use original CLI mode with --spectrograms and --labels arguments")

