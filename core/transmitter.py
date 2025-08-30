#!/usr/bin/env python3
"""
Transmitter Module
Transmitter with GNU Radio and channel coding integration
"""

import numpy as np
import logging
from typing import List
import time

# Import existing modules (with error handling)
try:
    import mapper
    import transmitters
    from gnuradio import gr, blocks, channels
    GNU_RADIO_AVAILABLE = True
except ImportError:
    GNU_RADIO_AVAILABLE = False

# Import Sionna-based channel coding
try:
    from sionna_channel_coding import SionnaChannelCoding, MCS_TABLE
    SIONNA_FEC_AVAILABLE = True
except ImportError:
    SIONNA_FEC_AVAILABLE = False

# Enhanced DeepMIMO + NeoRadium integration
try:
    from deepmimo_neoradium_integration import get_enhanced_channel_info, ENHANCED_CHANNEL_AVAILABLE
    ENHANCED_CHANNEL_AVAILABLE = get_enhanced_channel_info()['enhanced_mode_available']
except ImportError:
    ENHANCED_CHANNEL_AVAILABLE = False

# Set up logging
logger = logging.getLogger(__name__)


class GnuRadioTransmitter:
    """GNU Radio-based transmitter with channel coding"""
    
    def __init__(self, modulation="QPSK"):
        self.modulation = modulation
        
        # Map RadioML modulation names to GNU Radio transmitter classes
        self.modulation_map = {
            "BPSK": 0,      # Index in discrete transmitters
            "QPSK": 1, 
            "8PSK": 2,
            "QAM16": 4,     # transmitter_qam16 (was wrong: using 4 instead of actual QAM16 index)
            "16QAM": 4,     # transmitter_qam16
            "QAM64": 5,     # transmitter_qam64 (was wrong: using 5 instead of actual QAM64 index)  
            "64QAM": 5,     # transmitter_qam64
            "QAM256": 6     # transmitter_qam256
        }
        
        self.transmitter_index = self.modulation_map.get(modulation, 1)  # Default to QPSK
        logger.info(f"GNU Radio transmitter initialized: {modulation} -> discrete[{self.transmitter_index}]")
    
    def _generate_signal_fallback(self, coded_bits, target_length):
        """Improved signal generation with proper QPSK mapping and RRC filtering"""
        
        from scipy import signal as sp_signal
        
        # Convert bits to numpy array if needed
        if hasattr(coded_bits, 'numpy'):
            coded_bits = coded_bits.numpy()
        coded_bits = np.array(coded_bits, dtype=int)
        
        bits_per_symbol = {'BPSK': 1, 'QPSK': 2, '8PSK': 3, '16QAM': 4, '64QAM': 6, 'QAM256': 8}
        samples_per_symbol = 8
        
        bps = bits_per_symbol.get(self.modulation, 2)
        
        # Generate symbols with proper constellation mapping
        symbols = []
        for i in range(0, len(coded_bits)-bps+1, bps):
            bits = coded_bits[i:i+bps]
            
            if self.modulation == 'BPSK':
                symbols.append(-1 if bits[0] == 0 else 1)
            elif self.modulation == 'QPSK':
                # Use GNU Radio compatible mapping [0,1,3,2] -> constellation
                constellation = np.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=np.complex64) / np.sqrt(2)
                
                bit_pair = (bits[0], bits[1])
                if bit_pair == (0, 0):
                    symbol_idx = 0  # constellation[0]
                elif bit_pair == (0, 1):
                    symbol_idx = 1  # constellation[1]
                elif bit_pair == (1, 0):
                    symbol_idx = 3  # constellation[3]
                elif bit_pair == (1, 1):
                    symbol_idx = 2  # constellation[2]
                
                symbols.append(constellation[symbol_idx])
            else:
                # Default to QPSK
                constellation = np.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=np.complex64) / np.sqrt(2)
                bit_pair = (bits[0], bits[1])
                if bit_pair == (0, 0):
                    symbol_idx = 0
                elif bit_pair == (0, 1):
                    symbol_idx = 1
                elif bit_pair == (1, 0):
                    symbol_idx = 3
                elif bit_pair == (1, 1):
                    symbol_idx = 2
                else:
                    symbol_idx = 0
                symbols.append(constellation[symbol_idx])
        
        symbols = np.array(symbols, dtype=np.complex64)
        
        # Upsample by inserting zeros
        upsampled = np.zeros(len(symbols) * samples_per_symbol, dtype=np.complex64)
        upsampled[::samples_per_symbol] = symbols
        
        # Generate RRC filter
        alpha = 0.35  # Roll-off factor
        num_taps = 101
        t = np.arange(-num_taps//2, num_taps//2 + 1) / samples_per_symbol
        
        # RRC filter coefficients
        rrc_coeffs = []
        for time in t:
            if time == 0:
                rrc_coeffs.append(1.0 - alpha + (4*alpha/np.pi))
            elif abs(time) == 1/(4*alpha):
                rrc_coeffs.append((alpha/np.sqrt(2)) * ((1 + 2/np.pi) * np.sin(np.pi/(4*alpha)) + (1 - 2/np.pi) * np.cos(np.pi/(4*alpha))))
            else:
                numerator = np.sin(np.pi*time*(1-alpha)) + 4*alpha*time*np.cos(np.pi*time*(1+alpha))
                denominator = np.pi*time*(1 - (4*alpha*time)**2)
                rrc_coeffs.append(numerator / denominator)
        
        rrc_coeffs = np.array(rrc_coeffs)
        
        # Apply RRC filter
        filtered_signal = sp_signal.lfilter(rrc_coeffs, 1.0, upsampled)
        
        # Normalize power
        current_power = np.mean(np.abs(filtered_signal)**2)
        if current_power > 0:
            filtered_signal = filtered_signal / np.sqrt(current_power)
        
        # Pad or trim to target length
        if len(filtered_signal) < target_length:
            padded = np.zeros(target_length, dtype=np.complex64)
            padded[:len(filtered_signal)] = filtered_signal
            return padded
        else:
            return filtered_signal[:target_length]
    
    def generate_signal_from_bits(self, coded_bits, target_length):
        """Generate I/Q signal from coded bits using correct RadioML method: bits → bytes → unpacker → transmitter"""
        
        if not GNU_RADIO_AVAILABLE:
            raise RuntimeError("GNU Radio not installed or import failed. Please install GNU Radio (gnuradio, gr-blocks) and ensure it is importable in this environment.")
        
        try:
            # 🎯 CORRECT RadioML method: coded_bits → bytes → packed_to_unpacked_bb → transmitter
            logger.info(f"Using CORRECT RadioML pipeline: coded_bits → bytes → unpacker → {self.modulation}")
            
            # Convert coded bits to bytes (pack 8 bits per byte)
            if len(coded_bits) == 0:
                # If no coded bits, generate random bytes
                num_bytes = max(target_length // 64, 1000)  # Ensure enough bytes
                packed_bytes = np.random.randint(0, 256, num_bytes, dtype=np.uint8)
                logger.info(f"Generated {num_bytes} random bytes for processing")
            else:
                # Pack coded bits into bytes (8 bits per byte)
                num_bytes = (len(coded_bits) + 7) // 8
                packed_bytes = []
                
                for i in range(num_bytes):
                    byte_val = 0
                    for j in range(8):
                        bit_idx = i * 8 + j
                        if bit_idx < len(coded_bits):
                            # LSB first (GNU Radio standard)
                            byte_val |= (int(coded_bits[bit_idx]) << j)
                        # If not enough bits, leave as 0
                    packed_bytes.append(byte_val)
                
                packed_bytes = np.array(packed_bytes, dtype=np.uint8)
                logger.info(f"Packed {len(coded_bits)} bits into {len(packed_bytes)} bytes")
            
            # Generate enough samples for target length
            tx_len = max(target_length, len(packed_bytes) * 8 * 8)  # 8 bits/byte * 8 samples/symbol
            
            # 🔑 KEY: Use the exact RadioML pipeline
            tb = gr.top_block()
            
            # 1. Source from packed bytes
            src = blocks.vector_source_b(packed_bytes.tolist(), False)
            
            # 2. Unpack bytes to bits (this is the KEY missing piece!)
            unpacker = blocks.packed_to_unpacked_bb(1, gr.GR_LSB_FIRST)
            
            # 3. Get the appropriate transmitter (same as original RadioML)
            discrete_transmitters = transmitters.transmitters["discrete"]
            if self.transmitter_index >= len(discrete_transmitters):
                self.transmitter_index = 1  # Default to QPSK
            
            transmitter_class = discrete_transmitters[self.transmitter_index]
            mod = transmitter_class()
            logger.info(f"Using transmitter: {transmitter_class.modname}")
            
            # 4. Sink to collect output
            snk = blocks.vector_sink_c()
            
            # 5. Connect the pipeline: bytes → unpacker → transmitter → sink
            tb.connect(src, unpacker, mod, snk)
            tb.run()
            
            # Get output
            raw_output = np.array(snk.data(), dtype=np.complex64)
            
            logger.info(f"✅ CORRECT RadioML pipeline completed!")
            logger.info(f"   Input: {len(packed_bytes)} bytes → {len(packed_bytes)*8} bits")
            logger.info(f"   Output: {len(raw_output)} I/Q samples")
            logger.info(f"   Average power: {np.mean(np.abs(raw_output)**2):.4f}")
            
            # Verify we got actual signal (not all zeros)
            if np.all(raw_output == 0):
                logger.warning("⚠️ Output signal is all zeros, something went wrong")
                return self._generate_signal_fallback(coded_bits, target_length)
            
            # Adjust to target length
            if len(raw_output) >= target_length:
                return raw_output[:target_length]
            else:
                # Pad with zeros if needed
                output = np.zeros(target_length, dtype=np.complex64)
                output[:len(raw_output)] = raw_output
                return output
                
        except Exception as e:
            logger.error(f"CORRECT RadioML pipeline failed: {e}")
            logger.info("Falling back to improved method...")
            return self._generate_signal_fallback(coded_bits, target_length)
    
    def _generate_with_coded_bits_properly(self, coded_bits, target_length):
        """Alternative method: Convert coded bits to proper format for GNU Radio"""
        
        try:
            if len(coded_bits) == 0:
                # If no coded bits provided, generate random bytes
                num_bytes = target_length // 8
                packed_bytes = np.random.randint(0, 256, num_bytes, dtype=np.uint8)
            else:
                # Pack coded bits into bytes
                num_bytes = (len(coded_bits) + 7) // 8
                packed_bytes = []
                
                for i in range(num_bytes):
                    byte_val = 0
                    for j in range(8):
                        bit_idx = i * 8 + j
                        if bit_idx < len(coded_bits):
                            byte_val = (byte_val << 1) | int(coded_bits[bit_idx])
                        else:
                            byte_val = byte_val << 1
                    packed_bytes.append(byte_val)
                
                packed_bytes = np.array(packed_bytes, dtype=np.uint8)
            
            # Create flowgraph with unpacker
            tb = gr.top_block()
            
            # Source from packed bytes
            src = blocks.vector_source_b(packed_bytes.tolist(), False)
            
            # Unpack to get individual bits
            unpacker = blocks.packed_to_unpacked_bb(1, gr.GR_MSB_FIRST)
            
            # Get transmitter
            discrete_transmitters = transmitters.transmitters["discrete"]
            transmitter_class = discrete_transmitters[self.transmitter_index]
            mod = transmitter_class()
            
            # Sink
            snk = blocks.vector_sink_c()
            
            # Connect: packed bytes -> unpacker -> transmitter -> sink
            tb.connect(src, unpacker, mod, snk)
            tb.run()
            
            # Get output
            output = np.array(snk.data(), dtype=np.complex64)
            
            logger.info(f"✅ Generated signal from coded bits with unpacker")
            logger.info(f"   Output length: {len(output)}")
            logger.info(f"   Average power: {np.mean(np.abs(output)**2):.4f}")
            
            # Adjust to target length
            if len(output) >= target_length:
                return output[:target_length]
            else:
                padded = np.zeros(target_length, dtype=np.complex64)
                padded[:len(output)] = output
                return padded
                
        except Exception as e:
            logger.error(f"Alternative generation also failed: {e}")
            raise

    def generate_signal_from_prbs_bytes(self, prbs_bytes, target_length):
        """Generate I/Q signal from PRBS bytes using exact RadioML method: bytes → unpacker → transmitter"""
        
        # Keep backward compatibility
        return self.generate_signal_from_shakespeare_bytes(prbs_bytes, target_length)
    
    def generate_signal_from_shakespeare_bytes(self, shakespeare_bytes, target_length):
        """Generate I/Q signal from Shakespeare bytes using exact RadioML method: bytes → unpacker → transmitter"""
        
        if not GNU_RADIO_AVAILABLE:
            raise RuntimeError("GNU Radio not installed or import failed. Please install GNU Radio (gnuradio) before running generation.")
        
        try:
            # 🎯 EXACT RadioML method: bytes → packed_to_unpacked_bb → transmitter
            logger.info(f"Using EXACT RadioML method: bytes → unpacker → {self.modulation}")
            
            # Convert bytes to numpy array if needed
            if isinstance(shakespeare_bytes, bytes):
                packed_bytes = np.frombuffer(shakespeare_bytes, dtype=np.uint8)
            else:
                packed_bytes = np.array(shakespeare_bytes, dtype=np.uint8)
            
            # Ensure we have enough bytes for target length
            bytes_needed = max(target_length // 64, len(packed_bytes))
            if len(packed_bytes) < bytes_needed:
                # Repeat bytes if needed
                repeat_factor = (bytes_needed // len(packed_bytes)) + 1
                packed_bytes = np.tile(packed_bytes, repeat_factor)
            
            # Use first portion we need
            packed_bytes = packed_bytes[:bytes_needed]
            
            logger.info(f"Processing {len(packed_bytes)} bytes")
            
            # 🔑 KEY: Use the exact RadioML pipeline
            tb = gr.top_block()
            
            # 1. Source from bytes
            src = blocks.vector_source_b(packed_bytes.tolist(), False)
            
            # 2. Unpack bytes to bits (this is the KEY step!)
            unpacker = blocks.packed_to_unpacked_bb(1, gr.GR_LSB_FIRST)
            
            # 3. Get the appropriate transmitter (same as original RadioML)
            discrete_transmitters = transmitters.transmitters["discrete"]
            if self.transmitter_index >= len(discrete_transmitters):
                self.transmitter_index = 1  # Default to QPSK
            
            transmitter_class = discrete_transmitters[self.transmitter_index]
            mod = transmitter_class()
            logger.info(f"Using transmitter: {transmitter_class.modname}")
            
            # 4. Sink to collect output
            snk = blocks.vector_sink_c()
            
            # 5. Connect the pipeline: bytes → unpacker → transmitter → sink
            tb.connect(src, unpacker, mod, snk)
            tb.run()
            
            # Get output
            raw_output = np.array(snk.data(), dtype=np.complex64)
            
            logger.info(f"✅ EXACT RadioML pipeline completed!")
            logger.info(f"   Input: {len(packed_bytes)} bytes")
            logger.info(f"   Output: {len(raw_output)} I/Q samples")
            logger.info(f"   Average power: {np.mean(np.abs(raw_output)**2):.4f}")
            
            # Verify we got actual signal (not all zeros)
            if np.all(raw_output == 0):
                logger.warning("⚠️ Output signal is all zeros, something went wrong")
                # Fall back to bits method
                bits = []
                for byte_val in shakespeare_bytes:
                    for bit_pos in range(8):
                        bit = (byte_val >> bit_pos) & 1
                        bits.append(bit)
                return self._generate_signal_fallback(bits, target_length)
            
            # Adjust to target length
            if len(raw_output) >= target_length:
                return raw_output[:target_length]
            else:
                # Pad with zeros if needed
                output = np.zeros(target_length, dtype=np.complex64)
                output[:len(raw_output)] = raw_output
                return output
                
        except Exception as e:
            logger.error(f"EXACT RadioML pipeline failed: {e}")
            logger.info("Falling back to bits method...")
            # Convert bytes to bits and use fallback
            bits = []
            for byte_val in shakespeare_bytes:
                for bit_pos in range(8):
                    bit = (byte_val >> bit_pos) & 1
                    bits.append(bit)
            return self._generate_signal_fallback(bits, target_length)


class Transmitter:
    """Transmitter with multiple backend support"""
    
    def __init__(self, standard, modulation, channel_coding):
        self.standard = standard
        self.modulation = modulation
        self.channel_coding = channel_coding
        
        # Validate inputs
        if standard not in ["WiFi", "LTE", "5G"]:
            raise ValueError(f"Unsupported standard: {standard}")
        if modulation not in ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"]:
            raise ValueError(f"Unsupported modulation: {modulation}")
    
    def _generate_signal_fallback(self, coded_bits, target_length):
        """Improved signal generation with proper QPSK mapping and RRC filtering"""
        
        from scipy import signal as sp_signal
        
        # Convert bits to numpy array if needed
        if hasattr(coded_bits, 'numpy'):
            coded_bits = coded_bits.numpy()
        coded_bits = np.array(coded_bits, dtype=int)
        
        bits_per_symbol = {'BPSK': 1, 'QPSK': 2, '8PSK': 3, '16QAM': 4, '64QAM': 6, 'QAM256': 8}
        samples_per_symbol = 8
        
        bps = bits_per_symbol.get(self.modulation, 2)
        
        # Generate symbols with proper constellation mapping
        symbols = []
        for i in range(0, len(coded_bits)-bps+1, bps):
            bits = coded_bits[i:i+bps]
            
            if self.modulation == 'BPSK':
                symbols.append(-1 if bits[0] == 0 else 1)
            elif self.modulation == 'QPSK':
                # Use GNU Radio compatible mapping [0,1,3,2] -> constellation
                constellation = np.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=np.complex64) / np.sqrt(2)
                
                bit_pair = (bits[0], bits[1])
                if bit_pair == (0, 0):
                    symbol_idx = 0  # constellation[0]
                elif bit_pair == (0, 1):
                    symbol_idx = 1  # constellation[1]
                elif bit_pair == (1, 0):
                    symbol_idx = 3  # constellation[3]
                elif bit_pair == (1, 1):
                    symbol_idx = 2  # constellation[2]
                
                symbols.append(constellation[symbol_idx])
            elif self.modulation == '8PSK':
                # Simple 8PSK mapping
                bit_val = sum(bit * (2**i) for i, bit in enumerate(reversed(bits[:3])))
                angle = 2 * np.pi * bit_val / 8
                symbols.append(np.exp(1j * angle))
            elif self.modulation == '16QAM':
                # Simple 16QAM mapping
                i_bits = bits[:2]
                q_bits = bits[2:4] if len(bits) >= 4 else [0, 0]
                i_val = -3 + 2 * (i_bits[0] * 2 + i_bits[1])
                q_val = -3 + 2 * (q_bits[0] * 2 + q_bits[1])
                symbols.append((i_val + 1j * q_val) / np.sqrt(10))
            elif self.modulation == '64QAM':
                # Simple 64QAM mapping
                i_bits = bits[:3]
                q_bits = bits[3:6] if len(bits) >= 6 else [0, 0, 0]
                i_val = -7 + 2 * (i_bits[0] * 4 + i_bits[1] * 2 + i_bits[2])
                q_val = -7 + 2 * (q_bits[0] * 4 + q_bits[1] * 2 + q_bits[2])
                symbols.append((i_val + 1j * q_val) / np.sqrt(42))
            elif self.modulation == 'QAM256':
                # Simple 256QAM mapping
                i_bits = bits[:4]
                q_bits = bits[4:8] if len(bits) >= 8 else [0, 0, 0, 0]
                i_val = -15 + 2 * (i_bits[0] * 8 + i_bits[1] * 4 + i_bits[2] * 2 + i_bits[3])
                q_val = -15 + 2 * (q_bits[0] * 8 + q_bits[1] * 4 + q_bits[2] * 2 + q_bits[3])
                symbols.append((i_val + 1j * q_val) / np.sqrt(170))
            else:
                # Default to QPSK
                constellation = np.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=np.complex64) / np.sqrt(2)
                bit_pair = (bits[0], bits[1])
                if bit_pair == (0, 0):
                    symbol_idx = 0
                elif bit_pair == (0, 1):
                    symbol_idx = 1
                elif bit_pair == (1, 0):
                    symbol_idx = 3
                elif bit_pair == (1, 1):
                    symbol_idx = 2
                else:
                    symbol_idx = 0
                symbols.append(constellation[symbol_idx])
        
        symbols = np.array(symbols, dtype=np.complex64)
        
        # Upsample by inserting zeros
        upsampled = np.zeros(len(symbols) * samples_per_symbol, dtype=np.complex64)
        upsampled[::samples_per_symbol] = symbols
        
        # Generate RRC filter
        alpha = 0.35  # Roll-off factor
        num_taps = 101
        t = np.arange(-num_taps//2, num_taps//2 + 1) / samples_per_symbol
        
        # RRC filter coefficients
        rrc_coeffs = []
        for time in t:
            if time == 0:
                rrc_coeffs.append(1.0 - alpha + (4*alpha/np.pi))
            elif abs(time) == 1/(4*alpha):
                rrc_coeffs.append((alpha/np.sqrt(2)) * ((1 + 2/np.pi) * np.sin(np.pi/(4*alpha)) + (1 - 2/np.pi) * np.cos(np.pi/(4*alpha))))
            else:
                numerator = np.sin(np.pi*time*(1-alpha)) + 4*alpha*time*np.cos(np.pi*time*(1+alpha))
                denominator = np.pi*time*(1 - (4*alpha*time)**2)
                rrc_coeffs.append(numerator / denominator)
        
        rrc_coeffs = np.array(rrc_coeffs)
        
        # Apply RRC filter
        filtered_signal = sp_signal.lfilter(rrc_coeffs, 1.0, upsampled)
        
        # Normalize power
        current_power = np.mean(np.abs(filtered_signal)**2)
        if current_power > 0:
            filtered_signal = filtered_signal / np.sqrt(current_power)
        
        # Pad or trim to target length
        if len(filtered_signal) < target_length:
            padded = np.zeros(target_length, dtype=np.complex64)
            padded[:len(filtered_signal)] = filtered_signal
            return padded
        else:
            return filtered_signal[:target_length]
    
    def _get_channel_coefficient(self, signal_length, speed_mps=5, sample_index=None):
        """Get channel coefficient using enhanced DeepMIMO + NeoRadium system"""
        
        sample_rate = 200e3
        
        # Get carrier frequency based on standard
        freq_map = {
            "WiFi": 2.4e9,
            "LTE": 2.5e9, 
            "5G": 3.5e9
        }
        carrier_frequency = freq_map.get(self.standard, 2.4e9)
        
        # Try enhanced DeepMIMO + NeoRadium channel first
        if ENHANCED_CHANNEL_AVAILABLE:
            try:
                # Initialize channel system
                from deepmimo_neoradium_integration import EnhancedChannelSystem
                enhanced_system = EnhancedChannelSystem()
                
                # Get channel with DeepMIMO parameters
                enhanced_channel, channel_info = enhanced_system.get_enhanced_channel(
                    standard=self.standard, frequency_hz=carrier_frequency, sample_index=sample_index
                )
                
                # Test with correct signal shape [1, samples]
                test_signal_2d = np.ones((1, signal_length), dtype=np.complex64)
                
                try:
                    # Apply channel to get coefficient
                    channel_result = enhanced_channel.applyToSignal(test_signal_2d)
                    
                    # Extract channel coefficient (ratio of output to input)
                    if hasattr(channel_result, 'data'):
                        # Handle Waveform object
                        output_signal = channel_result.data
                        if len(output_signal.shape) > 1 and output_signal.shape[0] == 1:
                            output_signal = output_signal[0]
                    elif hasattr(channel_result, 'shape') and len(channel_result.shape) > 1:
                        if channel_result.shape[0] == 1:
                            output_signal = channel_result[0]
                        else:
                            output_signal = channel_result.flatten()
                    else:
                        output_signal = np.array(channel_result).flatten()
                    
                    # Calculate average channel coefficient
                    input_signal = test_signal_2d[0]  # Original 1D test signal
                    
                    # Avoid division by zero
                    non_zero_mask = np.abs(input_signal) > 1e-10
                    if np.any(non_zero_mask):
                        coeffs = output_signal[non_zero_mask] / input_signal[non_zero_mask]
                        avg_coeff = np.mean(coeffs)
                        print(f"✅ Enhanced channel coefficient: {abs(avg_coeff):.4f}")
                        return float(avg_coeff)
                    else:
                        return 1.0
                        
                except Exception as coeff_error:
                    print(f"❌ Enhanced channel coefficient calculation failed: {coeff_error}")
                    return 1.0  # Unity coefficient fallback
                    
            except Exception as e:
                logger.warning(f"Enhanced channel system failed: {e}, using unity coefficient")
                return 1.0
        
        # Fallback: Unity coefficient (no channel effect)
        logger.info("Using unity channel coefficient (no channel modeling)")
        return 1.0 