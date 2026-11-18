"""
Data Loader Utility.
Loads benchmark JSON files and parses them into strongly-typed domain models.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
from src.models.domain import (
    Recipe,
    Workstation,
    AgentState,
    ShelterNode,
    RoadEdge,
    ReliefVehicle
)
from src.models.kitchen import KitchenGrid
from src.models.logistics import LogisticsNetwork

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

def get_data_path(filename: str) -> Path:
    return DATA_DIR / filename

def load_recipes() -> Dict[str, Recipe]:
    path = get_data_path("recipes.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    recipes = {}
    for r_id, r_data in data["recipes"].items():
        recipes[r_id] = Recipe(**r_data)
    return recipes

def load_kitchen_layout(layout_id: str = "cramped_relief_tent") -> KitchenGrid:
    path = get_data_path("kitchen_layouts.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if layout_id not in data["layouts"]:
        raise KeyError(f"Layout '{layout_id}' not found in {path}")

    layout_data = data["layouts"][layout_id]
    
    workstations = {}
    for w_id, w_info in layout_data["workstations"].items():
        workstations[w_id] = Workstation(
            id=w_id,
            type=w_info["type"],
            coord=tuple(w_info["coord"]),
            access_points=[tuple(p) for p in w_info["access_points"]],
            capacity=w_info.get("capacity", 1)
        )

    agents = []
    for a_info in layout_data.get("default_agents", []):
        agents.append(AgentState(
            id=a_info["id"],
            role=a_info["role"],
            coord=tuple(a_info["initial_coord"])
        ))

    return KitchenGrid(
        grid_lines=layout_data["grid"],
        workstations=workstations,
        agents=agents
    )

def load_logistics_network() -> LogisticsNetwork:
    path = get_data_path("relief_network.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = {n_id: ShelterNode(**n_info) for n_id, n_info in data["nodes"].items()}
    edges = [RoadEdge(**e_info) for e_info in data["edges"]]
    vehicles = [ReliefVehicle(**v_info) for v_info in data["vehicles"]]

    return LogisticsNetwork(nodes=nodes, edges=edges, vehicles=vehicles)

def load_disaster_scenarios() -> List[dict]:
    path = get_data_path("disaster_scenarios.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["scenarios"]
