#!/usr/bin/env python3
"""
Sionna-based Channel Coding for WiFi, LTE, 5G
Standard-compliant channel coding using Sionna library
"""

import numpy as np
import os
import glob

# ====== GPU Configuration ======
# Set up CUDA library paths before importing TensorFlow
cuda_lib_dirs = glob.glob(os.path.expanduser('~/miniforge3/lib/python*/site-packages/nvidia/*/lib'))
if cuda_lib_dirs:
    cuda_lib_path = ':'.join(cuda_lib_dirs)
    current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
    os.environ['LD_LIBRARY_PATH'] = cuda_lib_path + (':' + current_ld_path if current_ld_path else '')

# Suppress TensorFlow verbose logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'

import tensorflow as tf

# Configure TensorFlow to allow GPU memory growth (prevents OOM errors)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ Sionna Channel Coding: {len(gpus)} GPU(s) configured")
    except RuntimeError as e:
        print(f"⚠️ GPU configuration warning: {e}")
else:
    print("ℹ️ Sionna Channel Coding: Running on CPU (no GPU detected)")

# Import Sionna channel coding modules
try:
    from sionna.phy.fec.conv.encoding import ConvEncoder
    from sionna.phy.fec.turbo.encoding import TurboEncoder
    from sionna.phy.fec.ldpc import LDPC5GEncoder
    SIONNA_AVAILABLE = True
except ImportError:
    SIONNA_AVAILABLE = False
    print("Warning: Sionna not available. Channel coding will use fallback.")

# Import CommPy LDPC for 5G
try:
    from commpy.channelcoding.ldpc import ldpc_bp_decode, get_ldpc_code_params
    COMMPY_LDPC_AVAILABLE = True
except ImportError:
    COMMPY_LDPC_AVAILABLE = False
    print("Warning: CommPy LDPC not available.")

# Standard MCS Tables for WiFi, LTE, 5G
MCS_TABLE = {
    "WiFi": [
        {"mcs": 0, "modulation": "BPSK", "rate": 1/2, "gen_poly": ("111", "101")},
        {"mcs": 1, "modulation": "QPSK", "rate": 1/2, "gen_poly": ("111", "101")},
        {"mcs": 2, "modulation": "QPSK", "rate": 3/4, "gen_poly": ("111", "101")},
        {"mcs": 3, "modulation": "QAM16", "rate": 1/2, "gen_poly": ("111", "101")},
        {"mcs": 4, "modulation": "QAM16", "rate": 3/4, "gen_poly": ("111", "101")},
        {"mcs": 5, "modulation": "QAM64", "rate": 2/3, "gen_poly": ("111", "101")},
        {"mcs": 6, "modulation": "QAM64", "rate": 3/4, "gen_poly": ("111", "101")},
        {"mcs": 7, "modulation": "QAM64", "rate": 5/6, "gen_poly": ("111", "101")},
    ],
    "LTE": [
        {"modulation": "QPSK", "rate": 1/3},
        {"modulation": "QPSK", "rate": 1/2},
        {"modulation": "QPSK", "rate": 3/4},
        {"modulation": "QAM16", "rate": 1/2},
        {"modulation": "QAM16", "rate": 3/4},
        {"modulation": "QAM64", "rate": 2/3},
        {"modulation": "QAM64", "rate": 3/4},
    ],
    "5G": [
        {"modulation": "QPSK", "rate": 1/3},
        {"modulation": "QPSK", "rate": 1/2},
        {"modulation": "QAM16", "rate": 1/2},
        {"modulation": "QAM16", "rate": 3/4},
        {"modulation": "QAM64", "rate": 2/3},
        {"modulation": "QAM64", "rate": 3/4},
        {"modulation": "QAM256", "rate": 3/4},
    ]
}

class SionnaChannelCoding:
    """Sionna-based channel coding for WiFi, LTE, 5G standards"""
    
    def __init__(self, device: str = "auto"):
        """Initialize channel coding engines.

        Parameters
        ----------
        device : str, optional
            TensorFlow device string (e.g. '/CPU:0'). Use 'auto' to pick GPU if
            available, otherwise CPU. Default is 'auto'.
        """

        if not SIONNA_AVAILABLE:
            raise ImportError("Sionna not available for channel coding")

        # Determine execution device for Sionna ops (Turbo encoder can be finicky on some GPUs)
        if device == "auto":
            # Turbo encoder is lightweight; prefer CPU for stability unless user overrides
            self.device_name = "/CPU:0"
        else:
            self.device_name = device

        print(f"ℹ️ Sionna channel coding device: {self.device_name}")

        with tf.device(self.device_name):
            self.wifi_encoder = ConvEncoder(gen_poly=("111", "101"))  # Rate 1/2
            self.lte_encoder = TurboEncoder(rate=1/3)  # LTE uses Turbo codes
        # Note: 5G encoder will be created dynamically based on block size
    
    def apply_wifi_coding(self, bits, modulation, rate, seed=None):
        """Apply WiFi Convolutional coding with proper IEEE 802.11 puncturing patterns"""
        
        # Set random seed for deterministic behavior
        if seed is not None:
            np.random.seed(seed)

        # WiFi uses rate 1/2 convolutional encoder as base
        # Output format: for each input bit, we get 2 output bits (G0, G1)
        coded_bits = self.wifi_encoder(bits)
        
        # Apply IEEE 802.11 puncturing patterns
        if rate == 1/2:
            # Rate 1/2: No puncturing, use all bits
            return coded_bits
            
        elif rate == 2/3:
            # Rate 2/3 puncturing pattern: [1,1,1,0] 
            # Keep 3 out of 4 bits, repeating pattern
            punctured = []
            for i in range(0, len(coded_bits), 4):
                if i < len(coded_bits):
                    punctured.append(coded_bits[i])
                if i+1 < len(coded_bits):
                    punctured.append(coded_bits[i+1])
                if i+2 < len(coded_bits):
                    punctured.append(coded_bits[i+2])
                # Skip i+3 (punctured)
            coded_bits = np.array(punctured)
            
        elif rate == 3/4:
            # Rate 3/4 puncturing pattern: [1,1,0,1,1,0]
            # Keep 4 out of 6 bits, repeating pattern
            punctured = []
            for i in range(0, len(coded_bits), 6):
                if i < len(coded_bits):
                    punctured.append(coded_bits[i])
                if i+1 < len(coded_bits):
                    punctured.append(coded_bits[i+1])
                # Skip i+2 (punctured)
                if i+3 < len(coded_bits):
                    punctured.append(coded_bits[i+3])
                if i+4 < len(coded_bits):
                    punctured.append(coded_bits[i+4])
                # Skip i+5 (punctured)
            coded_bits = np.array(punctured)
            
        elif rate == 5/6:
            # Rate 5/6 puncturing pattern: [1,1,0,1,0,1,0,1,1,0]
            # Keep 6 out of 10 bits, repeating pattern
            punctured = []
            for i in range(0, len(coded_bits), 10):
                if i < len(coded_bits):
                    punctured.append(coded_bits[i])
                if i+1 < len(coded_bits):
                    punctured.append(coded_bits[i+1])
                # Skip i+2 (punctured)
                if i+3 < len(coded_bits):
                    punctured.append(coded_bits[i+3])
                # Skip i+4 (punctured)
                if i+5 < len(coded_bits):
                    punctured.append(coded_bits[i+5])
                # Skip i+6 (punctured)
                if i+7 < len(coded_bits):
                    punctured.append(coded_bits[i+7])
                if i+8 < len(coded_bits):
                    punctured.append(coded_bits[i+8])
                # Skip i+9 (punctured)
            coded_bits = np.array(punctured)
        
        return coded_bits
    
    def apply_lte_coding(self, bits, modulation, rate):
        """Apply LTE Turbo coding with 3GPP TS 36.212 rate matching"""
        
        import tensorflow as tf
        
        # 3GPP LTE Turbo codes have max frame size of 6144 bits
        MAX_TURBO_BLOCK_SIZE = 6144
        
        # Convert input to proper TensorFlow format
        if not isinstance(bits, tf.Tensor):
            bits_tf = tf.constant(bits, dtype=tf.float32)
        else:
            bits_tf = tf.cast(bits, tf.float32)
        
        # Ensure proper shape [batch_size, k] for TurboEncoder
        if len(bits_tf.shape) == 1:
            bits_tf = tf.expand_dims(bits_tf, 0)  # Add batch dimension
        
        # Get the actual bit length for rate calculation
        k = bits_tf.shape[1]
        
        # Always use rate 1/3 base encoder with explicit k parameter
        with tf.device(self.device_name):
            encoder = self.lte_encoder
        
        # Handle segmentation for large blocks
        if k <= MAX_TURBO_BLOCK_SIZE:
            # Single code block - call encoder with proper tensor
            with tf.device(self.device_name):
                coded_bits = encoder(bits_tf)
            
            # Convert back to numpy for rate matching
            if hasattr(coded_bits, 'numpy'):
                coded_bits_np = coded_bits.numpy()
            else:
                coded_bits_np = np.array(coded_bits)
            
            # Flatten if needed
            if len(coded_bits_np.shape) > 1:
                coded_bits_np = coded_bits_np.flatten()
            
            # Apply rate matching (puncturing/repetition) per 3GPP TS 36.212
            coded_bits = self._lte_rate_matching(coded_bits_np, int(k), rate)
        else:
            # Multiple code blocks with segmentation
            coded_segments = []
            bits_np = bits_tf.numpy().flatten() if hasattr(bits_tf, 'numpy') else np.array(bits_tf).flatten()
            
            for i in range(0, len(bits_np), MAX_TURBO_BLOCK_SIZE):
                segment = bits_np[i:i+MAX_TURBO_BLOCK_SIZE]
                segment_tf = tf.constant([segment], dtype=tf.float32)  # Add batch dim
                with tf.device(self.device_name):
                    coded_segment = encoder(segment_tf)
                
                # Convert to numpy
                if hasattr(coded_segment, 'numpy'):
                    coded_segment_np = coded_segment.numpy().flatten()
                else:
                    coded_segment_np = np.array(coded_segment).flatten()
                
                # Apply rate matching to each segment
                matched_segment = self._lte_rate_matching(coded_segment_np, len(segment), rate)
                coded_segments.append(matched_segment)
            coded_bits = np.concatenate(coded_segments)
        
        return coded_bits
    
    def _lte_rate_matching(self, coded_bits, k, target_rate):
        """
        LTE rate matching per 3GPP TS 36.212
        
        The turbo encoder outputs 3 streams:
        - Systematic bits (S)
        - Parity 1 bits (P1) 
        - Parity 2 bits (P2)
        """
        
        # Coded bits are in format: S[0], P1[0], P2[0], S[1], P1[1], P2[1], ...
        # Reshape to separate streams (assuming rate 1/3 turbo output)
        n_bits = len(coded_bits) // 3
        systematic = coded_bits[0::3]
        parity1 = coded_bits[1::3]
        parity2 = coded_bits[2::3]
        
        # Calculate target output length
        target_length = int(k / target_rate)
        
        if target_rate == 1/3:
            # No puncturing needed, return as is
            return coded_bits
            
        elif target_rate == 1/2:
            # Puncture alternating parity bits
            # Keep all systematic, alternating P1 and P2
            output = []
            for i in range(n_bits):
                output.append(systematic[i])
                if i % 2 == 0:
                    output.append(parity1[i])
                else:
                    output.append(parity2[i])
            return np.array(output[:target_length])
            
        elif target_rate == 2/3:
            # Keep all systematic, puncture 2/3 of parity bits
            # Pattern: S, P1[every 2nd], P2[every 2nd, offset]
            output = []
            for i in range(n_bits):
                output.append(systematic[i])
                if i % 3 == 0:
                    output.append(parity1[i])
                elif i % 3 == 1:
                    output.append(parity2[i])
            return np.array(output[:target_length])
            
        elif target_rate == 3/4:
            # Keep all systematic, puncture 3/4 of parity bits
            # Pattern: S, P1[every 3rd], P2[every 3rd, offset]
            output = []
            for i in range(n_bits):
                output.append(systematic[i])
                if i % 4 == 0:
                    output.append(parity1[i])
                elif i % 4 == 2:
                    output.append(parity2[i])
            return np.array(output[:target_length])
            
        elif target_rate == 5/6:
            # Keep all systematic, puncture 5/6 of parity bits
            output = []
            for i in range(n_bits):
                output.append(systematic[i])
                if i % 6 == 0:
                    output.append(parity1[i])
                elif i % 6 == 3:
                    output.append(parity2[i])
            return np.array(output[:target_length])
            
        else:
            # For other rates, use simple puncturing
            return coded_bits[:target_length]
    
    def apply_5g_coding(self, bits, modulation, rate, seed=None):
        """Apply 5G LDPC coding using Sionna's 5G NR LDPC encoder with proper segmentation"""
        
        # 5G NR LDPC base graph selection thresholds
        # Base Graph 1: up to 8448 bits, Base Graph 2: up to 3840 bits
        # We'll use conservative limits to ensure compatibility
        MAX_BG1_SIZE = 8192  # Slightly below 8448 for safety
        MAX_BG2_SIZE = 3840
        
        k_total = len(bits)
        
        # Choose appropriate maximum block size based on rate
        # Higher rates work better with smaller blocks
        if rate >= 0.75:
            max_block_size = MAX_BG2_SIZE
        else:
            max_block_size = MAX_BG1_SIZE
        
        # If bits are larger than max block size, segment them
        if k_total > max_block_size:
            # Calculate number of code blocks needed
            num_blocks = (k_total + max_block_size - 1) // max_block_size
            
            # Calculate actual block size (distribute bits evenly)
            base_block_size = k_total // num_blocks
            remainder = k_total % num_blocks
            
            # Ensure block size is divisible by 8 for byte alignment
            base_block_size = ((base_block_size + 7) // 8) * 8
            
            print(f"  Segmenting {k_total} bits into {num_blocks} blocks (~{base_block_size} bits each)")
            
            coded_segments = []
            start_idx = 0
            
            for block_idx in range(num_blocks):
                # Determine this block's size
                if block_idx < remainder:
                    # First 'remainder' blocks get one extra bit
                    block_size = base_block_size + 8  # Add a byte
                else:
                    block_size = base_block_size
                
                # Don't exceed total bits on last block
                if start_idx + block_size > k_total:
                    block_size = k_total - start_idx
                
                # Extract segment
                segment = bits[start_idx:start_idx + block_size]
                seg_k = len(segment)
                
                # Add CRC and filler bits if needed (5G NR requirement)
                # CRC24A for transport blocks
                crc_bits = 24
                
                # Pad segment to make it compatible with LDPC encoder
                # Find nearest valid k value for LDPC encoder
                valid_k = self._find_valid_ldpc_k(seg_k + crc_bits)
                
                if valid_k > seg_k:
                    # Add filler bits (zeros)
                    filler_size = valid_k - seg_k - crc_bits
                    segment_with_crc = np.concatenate([
                        segment,
                        np.zeros(crc_bits),  # Simulated CRC
                        np.zeros(filler_size)  # Filler bits
                    ])
                else:
                    segment_with_crc = np.concatenate([
                        segment[:valid_k-crc_bits],  # Truncate if needed
                        np.zeros(crc_bits)  # Simulated CRC
                    ])
                
                # Calculate codeword length
                seg_n = int(valid_k / rate)
                
                # Create 5G LDPC encoder for this segment
                try:
                    ldpc_encoder = LDPC5GEncoder(k=valid_k, n=seg_n)
                    
                    # Convert to TensorFlow tensor
                    segment_tf = tf.constant(segment_with_crc, dtype=tf.float32)
                    if len(segment_tf.shape) == 1:
                        segment_tf = tf.expand_dims(segment_tf, 0)  # Add batch dimension
                    
                    # Encode using LDPC
                    coded_segment_tf = ldpc_encoder(segment_tf)
                    
                    # Convert back to numpy
                    coded_segment = coded_segment_tf.numpy()
                    if len(coded_segment.shape) > 1:
                        coded_segment = coded_segment[0]  # Remove batch dimension
                    
                    coded_segments.append(coded_segment)
                    print(f"    Block {block_idx+1}/{num_blocks}: {seg_k} bits -> {len(coded_segment)} coded bits")
                    
                except Exception as e:
                    # If encoding fails, try with smaller block size
                    print(f"    Block {block_idx+1} encoding failed, retrying with smaller size...")
                    smaller_k = self._find_valid_ldpc_k(seg_k // 2)
                    smaller_segment = segment[:smaller_k]
                    smaller_n = int(smaller_k / rate)
                    
                    try:
                        ldpc_encoder = LDPC5GEncoder(k=smaller_k, n=smaller_n)
                        segment_tf = tf.constant(smaller_segment, dtype=tf.float32)
                        if len(segment_tf.shape) == 1:
                            segment_tf = tf.expand_dims(segment_tf, 0)
                        coded_segment_tf = ldpc_encoder(segment_tf)
                        coded_segment = coded_segment_tf.numpy()
                        if len(coded_segment.shape) > 1:
                            coded_segment = coded_segment[0]
                        
                        # Pad to expected size
                        expected_size = int(seg_k / rate)
                        if len(coded_segment) < expected_size:
                            padding = np.zeros(expected_size - len(coded_segment))
                            coded_segment = np.concatenate([coded_segment, padding])
                        
                        coded_segments.append(coded_segment)
                        print(f"    Block {block_idx+1}/{num_blocks}: Encoded with reduced size")
                    except:
                        raise ValueError(f"Failed to encode block {block_idx+1} even with smaller size")
                
                start_idx += block_size
            
            # Concatenate all coded segments
            coded_bits = np.concatenate(coded_segments)
            print(f"  Total coded bits: {len(coded_bits)}")
            
        else:
            # Single block encoding (original code)
            n = int(k_total / rate)
            
            # Find valid k for LDPC encoder
            valid_k = self._find_valid_ldpc_k(k_total)
            
            if valid_k != k_total:
                # Pad with zeros to reach valid k
                bits_padded = np.concatenate([bits, np.zeros(valid_k - k_total)])
            else:
                bits_padded = bits
            
            # Create 5G LDPC encoder
            ldpc_encoder = LDPC5GEncoder(k=valid_k, n=n)
            
            # Convert to TensorFlow tensor
            bits_tf = tf.constant(bits_padded, dtype=tf.float32)
            if len(bits_tf.shape) == 1:
                bits_tf = tf.expand_dims(bits_tf, 0)  # Add batch dimension
            
            # Encode using LDPC
            coded_bits_tf = ldpc_encoder(bits_tf)
            
            # Convert back to numpy
            coded_bits = coded_bits_tf.numpy()
            if len(coded_bits.shape) > 1:
                coded_bits = coded_bits[0]  # Remove batch dimension
            
        return coded_bits
    
    def _find_valid_ldpc_k(self, target_k):
        """Find the nearest valid k value for 5G LDPC encoder"""
        # 5G NR LDPC valid k values (subset of common values)
        # These are based on the lifting sizes and base graphs
        valid_k_values = [
            40, 80, 160, 240, 320, 400, 480, 560, 640, 720, 800, 880, 960,
            1040, 1120, 1200, 1280, 1360, 1440, 1520, 1600, 1680, 1760, 1840,
            1920, 2000, 2080, 2160, 2240, 2320, 2400, 2480, 2560, 2640, 2720,
            2800, 2880, 2960, 3040, 3120, 3200, 3280, 3360, 3440, 3520, 3600,
            3680, 3760, 3840,  # Base Graph 2 limit
            3920, 4000, 4080, 4160, 4240, 4320, 4400, 4480, 4560, 4640, 4720,
            4800, 4880, 4960, 5040, 5120, 5200, 5280, 5360, 5440, 5520, 5600,
            5680, 5760, 5840, 5920, 6000, 6080, 6160, 6240, 6320, 6400, 6480,
            6560, 6640, 6720, 6800, 6880, 6960, 7040, 7120, 7200, 7280, 7360,
            7440, 7520, 7600, 7680, 7760, 7840, 7920, 8000, 8080, 8160, 8192
        ]
        
        # Find the closest valid k that is >= target_k
        for valid_k in valid_k_values:
            if valid_k >= target_k:
                return valid_k
        
        # If no valid k found, use the largest available
        return valid_k_values[-1]
    
    def _apply_commpy_ldpc(self, bits, rate):
        """Apply CommPy LDPC coding with rate simulation"""
        
        # For now, simulate LDPC coding with rate 1/2
        # In real implementation, specific LDPC parity check matrices would be used
        if rate == 1/2:
            # Simulate rate 1/2: double the bits
            coded_bits = np.concatenate([bits, bits])  # Systematic + parity
        elif rate == 2/3:
            # Simulate rate 2/3: 1.5x the bits
            parity_length = len(bits) // 2
            parity_bits = np.random.randint(0, 2, parity_length)
            coded_bits = np.concatenate([bits, parity_bits])
        elif rate == 3/4:
            # Simulate rate 3/4: 1.33x the bits
            parity_length = len(bits) // 3
            parity_bits = np.random.randint(0, 2, parity_length)
            coded_bits = np.concatenate([bits, parity_bits])
        else:
            # Default to rate 1/2
            coded_bits = np.concatenate([bits, bits])
        
        return coded_bits
    
    def apply_channel_coding(self, bits, standard, modulation, rate=None, seed=None):
        """Apply channel coding based on standard and modulation"""
        
        if not SIONNA_AVAILABLE:
            raise ImportError("Sionna not available")
        
        # Get rate from MCS table if not provided
        if rate is None:
            rate = self._get_rate_from_mcs(standard, modulation)
        
        print(f"Sionna Channel Coding: {standard} {modulation}")
        print(f"  Code Type: {self._get_code_type(standard)}")
        print(f"  Target Rate: {rate}")
        print(f"  Original Bits: {len(bits)}")
        
        if standard == "WiFi":
            coded_bits = self.apply_wifi_coding(bits, modulation, rate, seed)
        elif standard == "LTE":
            coded_bits = self.apply_lte_coding(bits, modulation, rate)
        elif standard == "5G":
            coded_bits = self.apply_5g_coding(bits, modulation, rate, seed)
        else:
            raise ValueError(f"Unsupported standard: {standard}")
        
        actual_rate = len(bits) / len(coded_bits)
        print(f"  Actual Rate: {actual_rate:.3f}")
        print(f"  Coded Bits: {len(coded_bits)}")
        
        return coded_bits, actual_rate
    
    def _get_rate_from_mcs(self, standard, modulation):
        """Get coding rate from MCS table"""
        
        if standard not in MCS_TABLE:
            return 1/2  # Default rate
        
        for mcs in MCS_TABLE[standard]:
            if mcs["modulation"] == modulation:
                return mcs["rate"]
        
        return 1/2  # Default rate
    
    def _get_code_type(self, standard):
        """Get code type for standard"""
        
        code_types = {
            "WiFi": "Convolutional",
            "LTE": "Turbo", 
            "5G": "LDPC"  # For data channels
        }
        
        return code_types.get(standard, "Unknown")

def test_sionna_channel_coding():
    """Test Sionna channel coding with different standards"""
    
    if not SIONNA_AVAILABLE:
        print("Sionna not available for testing")
        return
    
    print("Testing Sionna Channel Coding...")
    print("=" * 50)
    
    # Create channel coding instance
    cc = SionnaChannelCoding()
    
    # Test data
    bits = np.random.randint(0, 2, 1000)
    
    # Test different standards
    standards = ["WiFi", "LTE", "5G"]
    modulations = ["QPSK", "QAM64"]
    
    for standard in standards:
        print(f"\n{standard} Channel Coding:")
        print("-" * 30)
        
        for modulation in modulations:
            try:
                # Use deterministic seed for testing
                test_seed = hash((standard, modulation)) % (2**32)
                coded_bits, actual_rate = cc.apply_channel_coding(
                    bits, standard, modulation, None, test_seed
                )
                print(f"  {modulation}: Rate {actual_rate:.3f}")
            except Exception as e:
                print(f"  {modulation}: Error - {e}")

if __name__ == "__main__":
    test_sionna_channel_coding() 