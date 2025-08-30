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

logger = logging.getLogger(__name__)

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

if __name__ == "__main__":
    exit(main())
