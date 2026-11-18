"""
Unit Tests for Phase 1 Data Models and Environment Foundations.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.utils.data_loader import (
    load_recipes,
    load_kitchen_layout,
    load_logistics_network,
    load_disaster_scenarios
)

def test_recipes_loading():
    recipes = load_recipes()
    assert len(recipes) >= 4
    assert "high_energy_lentil_stew" in recipes
    assert "diabetic_friendly_porridge" in recipes
    
    stew = recipes["high_energy_lentil_stew"]
    assert stew.nutritional_profile.calories_kcal > 500
    assert "vegan" in stew.dietary_flags
    assert len(stew.steps) == 5

def test_kitchen_grid_environment():
    grid = load_kitchen_layout("cramped_relief_tent")
    assert grid.height == 7
    assert grid.width == 7
    
    # Boundary wall should not be walkable
    assert not grid.is_walkable(0, 0)
    
    # Center corridor tile should be walkable
    assert grid.is_walkable(1, 3)
    
    # Check workstations
    assert "S1" in grid.workstations
    access_points = grid.get_workstation_access_points("S1")
    assert (1, 4) in access_points

def test_logistics_network_and_rerouting():
    network = load_logistics_network()
    assert len(network.nodes) >= 6
    assert len(network.edges) >= 7

    # Find standard shortest route to hospital
    path, time_cost = network.find_shortest_delivery_path(
        source="DEPOT_CENTRAL_KITCHEN",
        target="HOSPITAL_DISTRICT"
    )
    assert path == ["DEPOT_CENTRAL_KITCHEN", "JUNCTION_A", "HOSPITAL_DISTRICT"]
    assert time_cost == 12.0  # 8.0 + 4.0

    # Simulate road blockage on Edge E1 (DEPOT to JUNCTION_A)
    network.set_edge_blocked("E1", blocked=True)

    # Route should dynamically reroute via JUNCTION_B
    rerouted_path, rerouted_time = network.find_shortest_delivery_path(
        source="DEPOT_CENTRAL_KITCHEN",
        target="HOSPITAL_DISTRICT"
    )
    assert rerouted_path is not None
    assert "JUNCTION_B" in rerouted_path
    assert rerouted_time > time_cost  # Detour takes longer

def test_disaster_scenarios():
    scenarios = load_disaster_scenarios()
    assert len(scenarios) >= 2
    assert scenarios[0]["id"] == "scenario_cyclone_surge_and_flood"
    assert len(scenarios[0]["dynamic_events"]) >= 2

if __name__ == "__main__":
    test_recipes_loading()
    test_kitchen_grid_environment()
    test_logistics_network_and_rerouting()
    test_disaster_scenarios()
    print("All Phase 1 Environment Tests Passed!")
