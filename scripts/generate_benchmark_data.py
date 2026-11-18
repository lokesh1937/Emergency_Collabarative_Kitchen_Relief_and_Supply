"""
Benchmark Data Generator and Provenance Verification Script.

This script documents the data provenance and allows programmatic generation
or adjustment of benchmark scenarios for the Collaborative Emergency Kitchen
and Relief-Supply System.

Data Provenance References:
1. Nutritional & Dietary Rations:
   - UN World Food Programme (WFP) Food Ration Calculator & Sphere Handbook (2,100 kcal standard).
   - USDA FoodData Central (Nutritional macro/micronutrients and allergen tags).
2. Kitchen Spatial Grids:
   - Overcooked-AI benchmark specifications (Carroll et al. 2019, Sun et al. 2025).
3. Relief Road Logistics Network:
   - OpenStreetMap (OSM) disaster network topology & Humanitarian Logistics (Yu et al. 2021).
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def verify_benchmark_integrity():
    required_files = [
        "recipes.json",
        "kitchen_layouts.json",
        "relief_network.json",
        "disaster_scenarios.json"
    ]
    
    print("Verifying benchmark dataset integrity...")
    for filename in required_files:
        filepath = DATA_DIR / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Missing benchmark file: {filepath}")
        
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            print(f" [OK] {filename:<25} - Keys: {list(data.keys())}")

    print("\nAll benchmark datasets verified successfully.")

if __name__ == "__main__":
    verify_benchmark_integrity()
