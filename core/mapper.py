#!/usr/bin/env python3
import numpy as np
from gnuradio import gr

# Modulation types
BPSK = 0
QPSK = 1
PSK8 = 2
PAM4 = 3
QAM16 = 4
QAM64 = 5
QAM256 = 6

class mapper(gr.sync_block):
    """GNU Radio block for symbol mapping."""
    
    def __init__(self, modtype, symvals):
        gr.sync_block.__init__(self,
            name="mapper",
            in_sig=[np.uint8],
            out_sig=[np.complex64])
        
        self.modtype = modtype
        self.symvals = symvals
        
        # Define constellation mappings
        if modtype == BPSK:
            self.constellation = np.array([-1, 1], dtype=np.complex64)
        elif modtype == QPSK:
            self.constellation = np.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=np.complex64) / np.sqrt(2)
        elif modtype == PSK8:
            self.constellation = np.array([np.exp(1j * 2 * np.pi * i / 8) for i in range(8)], dtype=np.complex64)
        elif modtype == PAM4:
            self.constellation = np.array([-3, -1, 1, 3], dtype=np.complex64) / np.sqrt(5)
        elif modtype == QAM16:
            self.constellation = np.array([
                -3-3j, -3-1j, -3+3j, -3+1j,
                -1-3j, -1-1j, -1+3j, -1+1j,
                3-3j, 3-1j, 3+3j, 3+1j,
                1-3j, 1-1j, 1+3j, 1+1j
            ], dtype=np.complex64) / np.sqrt(10)
        elif modtype == QAM64:
            self.constellation = self._generate_qam64_constellation()
        elif modtype == QAM256:
            self.constellation = self._generate_qam256_constellation()
        else:
            raise ValueError(f"Unsupported modulation type: {modtype}")
    
    def _generate_qam64_constellation(self):
        """Generate 64-QAM constellation."""
        constellation = []
        for i in range(8):
            for j in range(8):
                real = (i - 3.5) * 2
                imag = (j - 3.5) * 2
                constellation.append(real + 1j * imag)
        return np.array(constellation, dtype=np.complex64) / np.sqrt(42)
    
    def _generate_qam256_constellation(self):
        """Generate 256-QAM constellation."""
        constellation = []
        for i in range(16):
            for j in range(16):
                real = (i - 7.5) * 2
                imag = (j - 7.5) * 2
                constellation.append(real + 1j * imag)
        return np.array(constellation, dtype=np.complex64) / np.sqrt(170)
    
    def work(self, input_items, output_items):
        """Map input symbols to constellation points."""
        in0 = input_items[0]
        out = output_items[0]
        
        # Map symbols using the constellation
        for i in range(len(in0)):
            if in0[i] < len(self.constellation):
                out[i] = self.constellation[in0[i]]
            else:
                out[i] = 0
        
        return len(in0)
    
    def get_constellation(self):
        """Get the constellation points."""
        return self.constellation 