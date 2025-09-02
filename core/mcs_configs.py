#!/usr/bin/env python
"""
MCS (Modulation and Coding Scheme) Configurations
Standard-compliant MCS definitions for WiFi, LTE, and 5G
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

@dataclass
class MCSConfig:
    """MCS Configuration"""
    mcs_index: int
    modulation: str
    code_rate: float
    bits_per_symbol: int
    standard: str
    name: str
    
    @property
    def mcs_name(self) -> str:
        """Generate standardized MCS name"""
        rate_str = f"{self.code_rate:.3f}".replace("0.", "").replace(".", "_")
        if rate_str.endswith("_"):
            rate_str = rate_str[:-1]
        return f"{self.modulation}_{rate_str}"

# Standard MCS Tables based on new_LWM configurations
MCS_TABLES = {
    "WiFi": [
        MCSConfig(0, "BPSK", 1/2, 1, "WiFi", "WiFi MCS 0"),
        MCSConfig(1, "QPSK", 1/2, 2, "WiFi", "WiFi MCS 1"), 
        MCSConfig(2, "QPSK", 3/4, 2, "WiFi", "WiFi MCS 2"),
        MCSConfig(3, "QAM16", 1/2, 4, "WiFi", "WiFi MCS 3"),
        MCSConfig(4, "QAM16", 3/4, 4, "WiFi", "WiFi MCS 4"),
        MCSConfig(5, "QAM64", 2/3, 6, "WiFi", "WiFi MCS 5"),
        MCSConfig(6, "QAM64", 3/4, 6, "WiFi", "WiFi MCS 6"),
        MCSConfig(7, "QAM64", 5/6, 6, "WiFi", "WiFi MCS 7"),
    ],
    "LTE": [
        MCSConfig(0, "QPSK", 1/3, 2, "LTE", "LTE MCS 0"),
        MCSConfig(1, "QPSK", 1/2, 2, "LTE", "LTE MCS 1"),
        MCSConfig(2, "QPSK", 3/4, 2, "LTE", "LTE MCS 2"),
        MCSConfig(3, "QAM16", 1/2, 4, "LTE", "LTE MCS 3"),
        MCSConfig(4, "QAM16", 3/4, 4, "LTE", "LTE MCS 4"),
        MCSConfig(5, "QAM64", 2/3, 6, "LTE", "LTE MCS 5"),
        MCSConfig(6, "QAM64", 3/4, 6, "LTE", "LTE MCS 6"),
    ],
    "5G": [
        MCSConfig(0, "QPSK", 1/3, 2, "5G", "5G MCS 0"),
        MCSConfig(1, "QPSK", 1/2, 2, "5G", "5G MCS 1"),
        MCSConfig(2, "QAM16", 1/2, 4, "5G", "5G MCS 2"),
        MCSConfig(3, "QAM16", 3/4, 4, "5G", "5G MCS 3"),
        MCSConfig(4, "QAM64", 2/3, 6, "5G", "5G MCS 4"),
        MCSConfig(5, "QAM64", 3/4, 6, "5G", "5G MCS 5"),
        MCSConfig(6, "QAM256", 3/4, 8, "5G", "5G MCS 6"),
    ]
}

class MCSManager:
    """MCS Configuration Manager"""
    
    def __init__(self):
        self.mcs_tables = MCS_TABLES
        logger.info("📋 MCS Manager initialized")
        for standard, configs in self.mcs_tables.items():
            logger.info(f"   {standard}: {len(configs)} MCS configurations")
    
    def get_mcs_configs(self, standard: str) -> List[MCSConfig]:
        """Get MCS configurations for a standard"""
        if standard not in self.mcs_tables:
            raise ValueError(f"Unknown standard: {standard}. Available: {list(self.mcs_tables.keys())}")
        return self.mcs_tables[standard]
    
    def get_mcs_config(self, standard: str, mcs_index: int) -> MCSConfig:
        """Get specific MCS configuration"""
        configs = self.get_mcs_configs(standard)
        if mcs_index >= len(configs):
            raise ValueError(f"MCS index {mcs_index} not available for {standard}. Max: {len(configs)-1}")
        return configs[mcs_index]
    
    def get_all_mcs_names(self, standard: str) -> List[str]:
        """Get all MCS names for a standard"""
        configs = self.get_mcs_configs(standard)
        return [config.mcs_name for config in configs]
    
    def get_mcs_dict(self, standard: str) -> Dict[str, MCSConfig]:
        """Get MCS configurations as dictionary"""
        configs = self.get_mcs_configs(standard)
        return {config.mcs_name: config for config in configs}
    
    def print_mcs_summary(self):
        """Print summary of all MCS configurations"""
        print("📋 MCS Configuration Summary:")
        print("=" * 60)
        
        for standard, configs in self.mcs_tables.items():
            print(f"\n🔷 {standard} ({len(configs)} MCS):")
            for config in configs:
                print(f"   MCS {config.mcs_index}: {config.mcs_name} "
                      f"({config.modulation}, rate={config.code_rate:.3f}, "
                      f"{config.bits_per_symbol} bits/symbol)")
        
        print(f"\n📊 Total MCS configurations: {sum(len(configs) for configs in self.mcs_tables.values())}")

# Convenience functions
def get_lte_mcs_configs() -> List[MCSConfig]:
    """Get LTE MCS configurations (7 total)"""
    return MCS_TABLES["LTE"]

def get_wifi_mcs_configs() -> List[MCSConfig]:
    """Get WiFi MCS configurations (8 total)"""
    return MCS_TABLES["WiFi"]

def get_5g_mcs_configs() -> List[MCSConfig]:
    """Get 5G MCS configurations (7 total)"""
    return MCS_TABLES["5G"]

def get_standard_mcs_dict(standard: str) -> Dict[str, Dict]:
    """Get MCS dictionary in legacy format for backward compatibility"""
    configs = MCS_TABLES[standard]
    legacy_dict = {}
    
    for config in configs:
        legacy_dict[config.mcs_name] = {
            'modulation': config.modulation,
            'code_rate': config.code_rate,
            'bits_per_symbol': config.bits_per_symbol
        }
    
    return legacy_dict

if __name__ == "__main__":
    # Demo
    manager = MCSManager()
    manager.print_mcs_summary()
    
    print("\n🎯 LTE MCS Names:")
    for name in manager.get_all_mcs_names("LTE"):
        print(f"   {name}")
