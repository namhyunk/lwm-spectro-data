#!/usr/bin/env python3
"""
Hardcoded scenario mappings to replace DeepMIMO loading
This eliminates the need for 11GB deepmimo_scenarios folder
"""

SCENARIO_UE_COUNTS = {
    'asu_campus_3p5': 131931,
    'city_0_newyork_3p5_lwm': 31719,
    'city_1_losangeles_3p5_lwm': 28542, 
    'city_2_chicago_3p5_lwm': 27800,
    'city_3_houston_3p5_lwm': 31108,
    'city_4_phoenix_3p5_lwm': 42372,
    'city_5_philadelphia_3p5_lwm': 39196,
    'city_6_miami_3p5_lwm': 42984,
    'city_7_sandiego_3p5_lwm': 36432,
    'city_8_dallas_3p5_lwm': 39330,
    'city_9_sanfrancisco_3p5_lwm': 40376,
    'city_10_austin_3p5_lwm': 34935,
    'city_11_santaclara_3p5_lwm': 33345,
    'city_12_fortworth_3p5_lwm': 38306,
    'city_13_columbus_3p5_lwm': 42720,
    'city_14_charlotte_3p5_lwm': 38232,
    'city_15_indianapolis_3p5_lwm': 39200,
    'city_16_sanfrancisco_3p5_lwm': 41808,
    'city_17_seattle_3p5_lwm': 37925,
    'city_18_denver_3p5_lwm': 43248,
    'city_19_oklahoma_3p5_lwm': 38352,
    'i1_2p4': 80601, 
}

def get_scenario_ue_count(scenario_name: str) -> int:
    """
    Get UE count for a scenario without loading DeepMIMO data
    
    Args:
        scenario_name: Name of the DeepMIMO scenario
        
    Returns:
        Number of UE positions for the scenario
    """
    return SCENARIO_UE_COUNTS.get(scenario_name, 131931)  # Default fallback

def is_scenario_supported(scenario_name: str) -> bool:
    """Check if scenario is supported without DeepMIMO loading"""
    return scenario_name in SCENARIO_UE_COUNTS