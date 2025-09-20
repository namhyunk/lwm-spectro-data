#!/usr/bin/env python3
"""
Spectrogram Utilities Module
Functions for generating and visualizing spectrograms
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy import signal
import pickle
import os
from fractions import Fraction

from .paths import get_spectrogram_base_dir

# 🎨 COLORBAR SETTINGS
# Option 1: Fixed range for consistent comparison
GLOBAL_VMIN = -120  # dB - noise floor level
GLOBAL_VMAX = -70   # dB - signal peak level

# Option 2: Adaptive range based on percentiles (better dynamic range visibility)
USE_ADAPTIVE_COLORBAR = True  # Set to False for fixed range
PERCENTILE_LOW = 5    # Ignore bottom 5% of values (noise floor)
PERCENTILE_HIGH = 95  # Ignore top 5% of values (outliers)

if USE_ADAPTIVE_COLORBAR:
    print(f"🎨 Using adaptive colorbar range (5th-95th percentile)")
else:
    print(f"🎨 Using fixed colorbar range: {GLOBAL_VMIN} to {GLOBAL_VMAX} dB")


def _resolve_base_dir(config_info):
    """Return the base directory for spectrogram artifacts."""

    return config_info.get('base_dir', str(get_spectrogram_base_dir()))


def generate_spectrogram(config_data, sample_rate=200e3, nperseg=64, noverlap=32, nfft=64, freq_limit_khz=None):
    """Generate spectrogram from I/Q data using scipy.signal.spectrogram with proper fftshift
    
    Args:
        config_data: Input I/Q data
        sample_rate: Sampling rate in Hz (default: 200e3)
        nperseg: Length of each segment for FFT
        noverlap: Number of points to overlap between segments
        nfft: Length of the FFT used
        freq_limit_khz: Optional frequency range limit in kHz (e.g., 25 for ±25kHz)
                       If None, uses full Nyquist range
    """
    
    spectrograms = []
    f_shifted = None  # Initialize outside loop
    
    for i in range(config_data.shape[0]):
        # Use complex IQ signal
        i_signal = config_data[i, 0, :]
        q_signal = config_data[i, 1, :]
        complex_signal = i_signal + 1j * q_signal
        
        # Use scipy.signal.spectrogram for complex signals with Gaussian window
        # Gaussian window provides optimal time-frequency localization and natural smoothing
        f, t, Sxx = signal.spectrogram(
            complex_signal,
            fs=sample_rate,
            window=('gaussian', nperseg/6),  # Gaussian with std=nperseg/6 for smooth transitions
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            mode='psd',  # Power spectral density
            return_onesided=False,  # For complex signals - gets both positive and negative frequencies
            scaling='density'
        )
        
        # 🔧 CRITICAL FIX: Apply fftshift to center frequencies around 0
        # This changes frequency order from [0, fs/2, -fs/2, 0) to [-fs/2, 0, fs/2)
        Sxx_shifted = np.fft.fftshift(Sxx, axes=0)
        
        # Only compute f_shifted once (it's the same for all signals)
        if f_shifted is None:
            f_shifted = np.fft.fftshift(f)
            
            # 🎯 NEW: Use FFT_size/4 bins for frequency axis (±100kHz → ±25kHz reduction)
            if freq_limit_khz is not None:
                # Calculate target bins as FFT_size/4
                target_bins = nfft // 4
                
                print(f"🎯 Using FFT/4 bins: {nfft} FFT → {target_bins} frequency bins")
                
                # Select center bins symmetrically around DC (0 Hz)
                total_bins = len(f_shifted)
                center_idx = total_bins // 2
                half_target = target_bins // 2
                start_idx = center_idx - half_target
                end_idx = center_idx + half_target
                
                f_shifted = f_shifted[start_idx:end_idx]
                print(f"🔧 Frequency range: ±{abs(f_shifted[-1])/1000:.1f} kHz")
        
        # Apply the same frequency selection to spectrogram data
        if freq_limit_khz is not None:
            # Use FFT_size/4 bins
            target_bins = nfft // 4
            total_bins = Sxx_shifted.shape[0]
            center_idx = total_bins // 2
            half_target = target_bins // 2
            start_idx = center_idx - half_target
            end_idx = center_idx + half_target
            
            Sxx_shifted = Sxx_shifted[start_idx:end_idx, :]
        
        # Convert to dB scale with proper dynamic range
        Sxx_log = 10 * np.log10(Sxx_shifted + 1e-12)  # Better noise floor
        
        # Crop to square shape if needed
        freq_bins, time_bins = Sxx_log.shape
        if freq_bins != time_bins:
            # Target square size is the smaller dimension (time bins)
            target_size = time_bins
            
            # Crop frequency axis to match time axis for square output
            if freq_bins > target_size:
                # Center crop the frequency axis
                center_freq = freq_bins // 2
                half_size = target_size // 2
                start_idx = center_freq - half_size
                end_idx = start_idx + target_size
                Sxx_log = Sxx_log[start_idx:end_idx, :]
                
                # Update frequency array for cropped region
                if i == 0 and f_shifted is not None:
                    f_shifted = f_shifted[start_idx:end_idx]
        
        spectrograms.append(Sxx_log)
    
    # 🚀 PRECISION: Using float32 for higher precision
    # float32 provides full precision for dB values at cost of 2x memory usage
    spectrograms_array = np.array(spectrograms, dtype=np.float32)
    print(f"💾 Using float32 for full precision (standard floating point)")
    
    # Verify square shape
    if spectrograms_array.shape[1] == spectrograms_array.shape[2]:
        print(f"✅ Square spectrogram: {spectrograms_array.shape[1]}x{spectrograms_array.shape[2]}")
    else:
        print(f"⚠️ Non-square spectrogram: {spectrograms_array.shape[1]}x{spectrograms_array.shape[2]}")
    
    return spectrograms_array, f_shifted, t


def show_popup_spectrogram(spectrograms_array, f, t, config_info, total_combinations):
    """Show first spectrogram as popup window with improved complex signal visualization"""
    
    print(f"🖼️  Showing first spectrogram as popup (FFT={config_info['nfft']})...")
    base_dir = _resolve_base_dir(config_info)
    
    # Check if GUI is available
    import os
    if not os.environ.get('DISPLAY') or matplotlib.get_backend() == 'agg':
        print(f"⚠️  GUI not available (DISPLAY={os.environ.get('DISPLAY', 'Not set')}, backend={matplotlib.get_backend()})")
        if 'base_path' in config_info:
            # Show approximate path where figures will be saved (with FFT size structure)
            base_path_parts = config_info['base_path'].split(os.sep)
            base_without_timestamp = os.sep.join(base_path_parts[:-1])
            example_path = os.path.join(base_without_timestamp, "[FFT_size]", config_info['session_timestamp'], "figures")
            rel_path = os.path.relpath(example_path, base_dir)
            print(f"📁 Spectrograms will be saved to: {rel_path}")
        else:
            print(f"📁 First spectrogram saved to: {base_dir}/figure/spectrograms/")
        print(f"🖼️  Please check the saved PNG files for visualization")
        return
    
    # Create figure with proper layout for complex signal analysis
    plt.figure(figsize=(14, 10))
    
    # 🔧 IMPROVED: Better colormap and scaling for complex signals
    # 🎨 Determine colorbar range
    if USE_ADAPTIVE_COLORBAR:
        # Use percentiles for better dynamic range visibility
        vmin = np.percentile(spectrograms_array, PERCENTILE_LOW)
        vmax = np.percentile(spectrograms_array, PERCENTILE_HIGH)
        # Add small margin for better visualization
        margin = (vmax - vmin) * 0.05
        vmin -= margin
        vmax += margin
    else:
        # Use global fixed range for consistent comparison
        vmin, vmax = GLOBAL_VMIN, GLOBAL_VMAX
    
    # Use imshow for pixel-perfect display without shading
    plt.imshow(spectrograms_array[0], 
               aspect='auto', 
               origin='lower',
               extent=[t[0]*1000, t[-1]*1000, f[0]/1000, f[-1]/1000],
               cmap='viridis', 
               vmin=vmin, 
               vmax=vmax,
               interpolation='none')
    
    # Create detailed title for complex signals
    title = f'🎯 COMPLEX SIGNAL SPECTROGRAM (FFT-Shifted) 🎯\n'
    title += f'{config_info["standard"]} {config_info["modulation"]} (Code Rate: {config_info["code_rate"]})\n'
    title += f'SNR: {config_info["snr"]}dB, Speed: {config_info["speed_name"]}, '
    title += f'Signal Length: {config_info["vec_length"]}, FFT: {config_info["nfft"]}'
    
    plt.title(title, fontsize=16, fontweight='bold', color='navy')
    plt.xlabel('Time (ms)', fontsize=14)
    plt.ylabel('Frequency (kHz) [Baseband]', fontsize=14)
    
    # 🔧 IMPROVED: Add zero frequency line for reference
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=1.5, label='f=0 (DC)')
    plt.legend(loc='upper right')
    
    cbar = plt.colorbar()
    cbar.set_label('Power Spectral Density (dB/Hz)', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 🔧 IMPROVED: Add complex signal analysis info
    info_text = f'Configuration 1/{total_combinations}\n'
    info_text += f'Complex I/Q Signal (RRC filtered)\n'
    info_text += f'8x Oversampled Baseband\n'
    
    # Show if frequency limiting is applied
    if config_info.get('standard') == 'WiFi' and abs(f[-1]/1000) <= 30:
        info_text += f'Frequency range: ±{f[-1]/1000:.1f} kHz (WiFi optimized)\n'
    else:
        info_text += f'Frequency range: ±{f[-1]/1000:.1f} kHz\n'
    
    info_text += f'Channel: DeepMIMO + NeoRadium\n'
    info_text += f'FFT-Shifted for proper display'
    
    plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes, 
            fontsize=10, verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.show(block=False)  # Non-blocking show
    print(f"✅ Complex signal spectrogram popup displayed with FFT-shift correction!")


def save_spectrogram_data(spectrograms_array, config_info, output_dir=None):
    """Save spectrogram data to hierarchical folder structure"""
    
    # Create FFT-specific hierarchical path
    if output_dir is None:
        # Get base path without timestamp and add FFT size + timestamp
        base_path_parts = config_info['base_path'].split(os.sep)
        timestamp = base_path_parts[-1]  # Get timestamp from end
        base_without_timestamp = os.sep.join(base_path_parts[:-1])  # Remove timestamp
        
        # Add FFT size and timestamp back
        fft_path = os.path.join(base_without_timestamp, f"{config_info['nfft']}FFT", timestamp)
        output_dir = os.path.join(fft_path, 'spectrograms')
    
    # Create comprehensive filename
    spec_filename = f"spectrogram_{config_info['vec_length']}samples_{config_info['nfft']}FFT.pkl"
    
    spec_output_path = os.path.join(output_dir, spec_filename)
    os.makedirs(output_dir, exist_ok=True)
    
    spectrogram_config = {
        'spectrograms': spectrograms_array,
        'configuration': {
            'standard': config_info['standard'],
            'modulation': config_info['modulation'],
            'code_rate': config_info['code_rate'],
            'channel_coding': config_info.get('channel_coding', 'unknown'),
            'snr': config_info['snr'],
            'speed': config_info['speed_name'],
            'signal_length': config_info['vec_length'],
            'fft_size': config_info['nfft'],
            'nperseg': config_info.get('nperseg', 32),
            'noverlap': config_info.get('noverlap', 16),
            'sample_rate': config_info.get('sample_rate', 200e3),
            'freq_resolution_hz': config_info.get('sample_rate', 200e3) / config_info['nfft'],
            'time_resolution_ms': (config_info.get('nperseg', 32) - config_info.get('noverlap', 16)) / config_info.get('sample_rate', 200e3) * 1000,
            'freq_bins': spectrograms_array.shape[1],
            'time_bins': spectrograms_array.shape[2]
        }
    }
    # Optional: store BS distance if available in config_info
    try:
        # Prefer meters; fallback to km keys for backward compatibility
        if 'distance_m' in config_info and config_info['distance_m'] is not None:
            spectrogram_config.setdefault('metadata', {})
            spectrogram_config['metadata']['distance_m'] = float(config_info['distance_m'])
        if 'distance_m_per_sample' in config_info and config_info['distance_m_per_sample'] is not None:
            spectrogram_config.setdefault('metadata', {})
            # Ensure it's JSON/pickle friendly list of floats
            per = [float(x) if x is not None else float('nan') for x in config_info['distance_m_per_sample']]
            spectrogram_config['metadata']['distance_m_per_sample'] = per
        if 'ue_index_per_sample' in config_info and config_info['ue_index_per_sample'] is not None:
            spectrogram_config.setdefault('metadata', {})
            spectrogram_config['metadata']['ue_index_per_sample'] = [int(x) for x in config_info['ue_index_per_sample']]
        for k in ('distance_km','distance_to_bs_km','bs_distance_km'):
            if k in config_info and config_info[k] is not None:
                if 'metadata' not in spectrogram_config:
                    spectrogram_config['metadata'] = {}
                spectrogram_config.setdefault('metadata', {})
                spectrogram_config['metadata']['distance_km'] = float(config_info[k])
                break
    except Exception:
        pass
    
    # Optional bitwise stability: quantize to 1e-7 grid deterministically
    try:
        arr64 = spectrogram_config['spectrograms'].astype(np.float64, copy=False)
        q = np.rint(arr64 * 1e7).astype(np.int32)
        spectrogram_config['spectrograms'] = (q.astype(np.float32) / 1e7).astype(np.float32)
    except Exception:
        pass
    with open(spec_output_path, "wb") as file_obj:
        pickle.dump(spectrogram_config, file_obj)
    
    # Get relative path for display
    rel_path = os.path.relpath(spec_output_path, _resolve_base_dir(config_info))
    print(f"💾 Saved spectrogram: {rel_path} ({spectrograms_array.nbytes/(1024**2):.1f}MB)")
    return spec_output_path


def save_spectrogram_visualization(spectrograms_array, f, t, config_info, output_dir=None):
    """Save spectrogram visualization with improved complex signal display"""
    
    # Create FFT-specific hierarchical path
    if output_dir is None:
        # Get base path without timestamp and add FFT size + timestamp
        base_path_parts = config_info['base_path'].split(os.sep)
        timestamp = base_path_parts[-1]  # Get timestamp from end
        base_without_timestamp = os.sep.join(base_path_parts[:-1])  # Remove timestamp
        
        # Add FFT size and timestamp back
        fft_path = os.path.join(base_without_timestamp, f"{config_info['nfft']}FFT", timestamp)
        output_dir = os.path.join(fft_path, 'figures')
    
    # Create comprehensive filename
    vis_filename = f"plot_{config_info['vec_length']}samples_{config_info['nfft']}FFT.png"
    
    vis_output_path = os.path.join(output_dir, vis_filename)
    os.makedirs(output_dir, exist_ok=True)
    
    # 🔧 NEW: 2x2 subplot for comparing samples 0, 1, 10, 11
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Sample indices to compare
    sample_indices = [0, 1, 10, 11]
    sample_titles = [
        "Sample 0 (Position 0, Time 0)",
        "Sample 1 (Position 0, Time 1)", 
        "Sample 10 (Position 10, Time 0)",
        "Sample 11 (Position 10, Time 1)"
    ]
    
    # Calculate common colormap limits across all samples
    all_samples = spectrograms_array[sample_indices]
    # 🎨 Determine colorbar range
    if USE_ADAPTIVE_COLORBAR:
        # Use percentiles for better dynamic range visibility
        vmin = np.percentile(spectrograms_array, PERCENTILE_LOW)
        vmax = np.percentile(spectrograms_array, PERCENTILE_HIGH)
        # Add small margin for better visualization
        margin = (vmax - vmin) * 0.05
        vmin -= margin
        vmax += margin
    else:
        # Use global fixed range for consistent comparison
        vmin, vmax = GLOBAL_VMIN, GLOBAL_VMAX
    
    # Plot each sample in subplot
    for idx, (sample_idx, title) in enumerate(zip(sample_indices, sample_titles)):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        
        # Ensure sample exists
        if sample_idx < spectrograms_array.shape[0]:
            sample_data = spectrograms_array[sample_idx]
        else:
            # Fallback to sample 0 if index doesn't exist
            sample_data = spectrograms_array[0]
            title = f"Sample {sample_idx} (fallback to Sample 0)"
        
        # Use imshow for pixel-perfect display without shading
        im = ax.imshow(sample_data, 
                       aspect='auto', 
                       origin='lower',
                       extent=[t[0]*1000, t[-1]*1000, f[0]/1000, f[-1]/1000],
                       cmap='viridis', 
                       vmin=vmin, 
                       vmax=vmax,
                       interpolation='none')
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (ms)', fontsize=10)
        ax.set_ylabel('Frequency (kHz) [Baseband]', fontsize=10)
        
        # Add zero frequency line for reference
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=1)
        ax.grid(True, alpha=0.3)
        
        # Add colorbar to each subplot
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('PSD (dB/Hz)', fontsize=9)
    
    # Create detailed title for the entire figure
    suptitle = f'Complex I/Q Signal Spectrograms (FFT-Shifted) - Multi-Sample Comparison\n'
    suptitle += f'{config_info["standard"]} {config_info["modulation"]} (Code Rate: {config_info["code_rate"]}) | '
    suptitle += f'SNR: {config_info["snr"]}dB, Speed: {config_info["speed_name"]} | '
    suptitle += f'Signal Length: {config_info["vec_length"]}, FFT: {config_info["nfft"]}'
    
    fig.suptitle(suptitle, fontsize=14, fontweight='bold')
    
    # Add overall analysis note
    fig.text(0.5, 0.02, f'📊 Position Comparison: Same Position (0,1) vs Different Position (10,11) | Time Comparison: Different Times | 8x Oversampled • RRC Filtered • FFT-Shifted Display', 
             ha='center', fontsize=10, style='italic',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.85, bottom=0.15)  # Make room for suptitle and note
    
    plt.savefig(vis_output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Get relative path for display
    rel_path = os.path.relpath(vis_output_path, _resolve_base_dir(config_info))
    print(f"🖼️  Saved visualization: {rel_path}")
    return vis_output_path


def process_spectrograms(config_data, config_info, current_combination, total_combinations, 
                        show_popup=False, nfft_sizes=[32, 128]):
    """Complete spectrogram processing pipeline"""
    
    first_popup_shown = False
    sample_rate = config_info.get('sample_rate', 200e3)
    nperseg = config_info.get('nperseg', 32)
    noverlap = config_info.get('noverlap', 16)
    
    for nfft in nfft_sizes:
        # 🔧 FIX: Ensure nfft is at least equal to nperseg to avoid scipy error
        if nfft < nperseg:
            adjusted_nfft = nperseg
            print(f"⚠️  Adjusted FFT size from {nfft} to {adjusted_nfft} (nperseg={nperseg})")
        else:
            adjusted_nfft = nfft
            
        print(f"📈 Generating spectrogram (FFT={adjusted_nfft})...")
        
        # Update config with current nfft
        config_info['nfft'] = adjusted_nfft
        
        # Always select center quarter (FFT/4) bins around DC for all standards
        # Note: generate_spectrogram() uses this non-None flag to pick nfft//4 center bins
        freq_limit = 0
        spectrograms_array, f, t = generate_spectrogram(
            config_data, sample_rate, nperseg, noverlap, adjusted_nfft, freq_limit_khz=freq_limit
        )
        
        # Show popup for first configuration
        if show_popup and not first_popup_shown and current_combination == 1:
            show_popup_spectrogram(spectrograms_array, f, t, config_info, total_combinations)
            first_popup_shown = True
        
        # Save spectrogram data
        save_spectrogram_data(spectrograms_array, config_info)
        
        # PNG visualization removed - only saving .pkl files
        # save_spectrogram_visualization(spectrograms_array, f, t, config_info)
    
    return first_popup_shown 


def generate_channel_comparison_plot(config_data, config_info, output_dir=None, 
                                   original_signal=None, channel_applied_signal=None):
    """
    Generate channel comparison plot showing actual signal processing stages
    
    Args:
        config_data: Final processed signals (with channel + noise)
        config_info: Configuration metadata
        output_dir: Output directory
        original_signal: Optional - original signal before channel (for true comparison)
        channel_applied_signal: Optional - signal after channel, before noise
    """
    
    # Create FFT-specific hierarchical path
    if output_dir is None:
        # Get base path without timestamp and add FFT size + timestamp
        base_path_parts = config_info['base_path'].split(os.sep)
        timestamp = base_path_parts[-1]  # Get timestamp from end
        base_without_timestamp = os.sep.join(base_path_parts[:-1])  # Remove timestamp
        
        # Add FFT size and timestamp back
        fft_path = os.path.join(base_without_timestamp, f"{config_info['nfft']}FFT", timestamp)
        output_dir = os.path.join(fft_path, 'figures')
    
    # Create comprehensive filename
    comparison_filename = f"channel_comparison_{config_info['vec_length']}samples_{config_info['nfft']}FFT.png"
    
    comparison_output_path = os.path.join(output_dir, comparison_filename)
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate spectrograms for comparison
    sample_rate = config_info.get('sample_rate', 200e3)
    nperseg = config_info.get('nperseg', 32)
    noverlap = config_info.get('noverlap', 16)
    nfft = config_info['nfft']
    
    # Prepare the 3 signal states for comparison
    if original_signal is not None and channel_applied_signal is not None:
        # TRUE COMPARISON: Use actual signal processing stages
        print("🔍 Creating TRUE channel comparison with actual signal stages")
        
        # Convert signals to RadioML format for spectrogram generation
        signal_states = []
        titles = ['Original Signal', 'Channel Applied', 'Channel + Noise']
        
        # 1. Original signal (before any processing)
        orig_data = np.zeros([1, 2, len(original_signal)], dtype=np.float32)
        orig_data[0, 0, :] = np.real(original_signal)
        orig_data[0, 1, :] = np.imag(original_signal)
        signal_states.append(orig_data)
        
        # 2. Channel applied signal (after channel, before noise)
        chan_data = np.zeros([1, 2, len(channel_applied_signal)], dtype=np.float32)
        chan_data[0, 0, :] = np.real(channel_applied_signal)
        chan_data[0, 1, :] = np.imag(channel_applied_signal)
        signal_states.append(chan_data)
        
        # 3. Final signal (after channel + noise)
        final_data = config_data[:1]  # Use first sample of final processed data
        signal_states.append(final_data)
        
    else:
        # FALLBACK: Use different samples or create variations
        print("⚠️ Creating FALLBACK comparison (no intermediate signals provided)")
        
        if config_data.shape[0] >= 3:
            # Use different samples from the dataset
            signal_states = [config_data[i:i+1] for i in range(3)]
            titles = ['Sample 1', 'Sample 2', 'Sample 3']
        else:
            # Generate spectrograms first, then create variations
            freq_limit = 25 if config_info.get('standard') == 'WiFi' else None
            spectrograms_array, f, t = generate_spectrogram(
                config_data, sample_rate, nperseg, noverlap, nfft, freq_limit_khz=freq_limit
            )
            
            # Create synthetic variations for comparison
            original = spectrograms_array[0]
            moderate_noise = original + np.random.normal(0, 0.5, original.shape)
            heavy_noise = original + np.random.normal(0, 1.0, original.shape)
            comparison_data = np.array([original, moderate_noise, heavy_noise])
            titles = ['Original', 'Moderate Channel', 'Heavy Channel']
            
            # Plot directly without regenerating spectrograms
            _plot_comparison_spectrograms(comparison_data, f, t, titles, config_info, comparison_output_path)
            return comparison_output_path
    
    # Generate spectrograms for each signal state
    comparison_data = []
    # Always select center quarter (FFT/4) bins around DC for all standards
    freq_limit = 0
    for signal_data in signal_states:
        spectrograms_array, f, t = generate_spectrogram(
            signal_data, sample_rate, nperseg, noverlap, nfft, freq_limit_khz=freq_limit
        )
        comparison_data.append(spectrograms_array[0])  # Use first sample for channel comparison
    
    comparison_data = np.array(comparison_data)
    
    # Plot the comparison
    _plot_comparison_spectrograms(comparison_data, f, t, titles, config_info, comparison_output_path)
    
    return comparison_output_path


def _plot_comparison_spectrograms(comparison_data, f, t, titles, config_info, output_path):
    """Helper function to plot the comparison spectrograms"""
    
    # Create 1x3 subplot figure with adjusted layout
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Common colormap limits for consistent comparison
    # 🎨 Determine colorbar range
    if USE_ADAPTIVE_COLORBAR:
        # Use percentiles for better dynamic range visibility
        vmin = np.percentile(comparison_data, PERCENTILE_LOW)
        vmax = np.percentile(comparison_data, PERCENTILE_HIGH)
        # Add small margin for better visualization
        margin = (vmax - vmin) * 0.05
        vmin -= margin
        vmax += margin
    else:
        # Use global fixed range for consistent comparison
        vmin, vmax = GLOBAL_VMIN, GLOBAL_VMAX
    
    for i, (ax, data, title) in enumerate(zip(axes, comparison_data, titles)):
        # Plot spectrogram
        # Use imshow for pixel-perfect display without shading
        im = ax.imshow(data, 
                       aspect='auto', 
                       origin='lower',
                       extent=[t[0]*1000, t[-1]*1000, f[0]/1000, f[-1]/1000],
                       cmap='viridis', 
                       vmin=vmin, 
                       vmax=vmax,
                       interpolation='none')
        
        # Customize each subplot
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time (ms)', fontsize=12)
        if i == 0:
            ax.set_ylabel('Frequency (kHz) [Baseband]', fontsize=12)
        
        # Add zero frequency line for reference
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        ax.grid(True, alpha=0.3)
        
        # Add colorbar to each subplot
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, aspect=30)
        if i == 1:  # Middle subplot
            cbar.set_label('Power Spectral Density (dB/Hz)', fontsize=11)
    
    # Add overall title
    fig.suptitle(f'Channel Processing Comparison - {config_info["standard"]} {config_info["modulation"]} '
                f'(SNR: {config_info["snr"]}dB, {config_info["vec_length"]} samples, FFT: {config_info["nfft"]})', 
                fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.82, bottom=0.15)
    
    # Save the comparison plot
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Get relative path for display
    rel_path = os.path.relpath(output_path, _resolve_base_dir(config_info))
    print(f"🖼️  Saved channel comparison: {rel_path}") 


 
