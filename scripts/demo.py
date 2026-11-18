"""
Collaborative Emergency Kitchen and Relief-Supply System.

Demonstrates:
  - Multi-Agent Path Finding (MAPF) & CSP Task Allocation with Infeasibility Diagnosis.
  - Bayesian Belief Updating & Risk-Aware Contingency Assessment.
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
from src.search_csp.pathfinding import MultiAgentKitchenPlanner, ReliefLogisticsRouter
from src.search_csp.csp_solver import ReliefKitchenCSP
from src.models.domain import MealOrder
from src.uncertainty.bayesian_engine import BayesianReliefReasoningEngine


def print_header(title: str):
    print("\n" + "=" * 76)
    print(f" {title.upper()}")
    print("=" * 76)


def run_milestone_demo():
    print_header("Emergency Relief AI System - Demonstration")

    # =========================================================================
    # STEP 1: Environment & Data Loading
    # =========================================================================
    print("\n[Loading] Grounded Datasets (WFP, USDA, Overcooked-AI, OSM)...")
    recipes = load_recipes()
    grid = load_kitchen_layout("cramped_relief_tent")
    logistics = load_logistics_network()
    scenarios = load_disaster_scenarios()

    print(f" -> Recipes loaded: {len(recipes)} recipes (Nutritional & Allergen profiles verified)")
    print(f" -> Kitchen Grid: {grid.height}x{grid.width} layout with {len(grid.workstations)} workstations")
    print(f" -> Relief Road Network: {len(logistics.nodes)} nodes, {len(logistics.edges)} road links")

    # =========================================================================
    # STEP 2: Multi-Agent Search & Road Routing
    # =========================================================================
    print_header("Multi-Agent Search & Road Routing")

    print("\n2.1 Kitchen Multi-Agent Path Finding (Time-Space A* Collision Avoidance):")
    mapf_planner = MultiAgentKitchenPlanner(grid)
    missions = [
        {"agent_id": "chef_1", "start": (1, 3), "goal": (1, 4), "priority": 10},  # Head cook to stove
        {"agent_id": "prep_assistant", "start": (3, 3), "goal": (3, 2), "priority": 5},  # Prep to cutting
        {"agent_id": "packager", "start": (5, 3), "goal": (5, 4), "priority": 7}   # Runner to delivery
    ]
    planned_paths = mapf_planner.plan_paths_for_agents(missions)
    for agent_id, path in planned_paths.items():
        print(f" -> {agent_id:<15}: Path length = {len(path)} steps | Trajectory: {path}")

    print("\n2.2 Relief Delivery Network Routing & Dynamic Flood Detour:")
    router = ReliefLogisticsRouter(logistics)
    normal_route = router.compute_delivery_route("AMBULANCE_VAN_V1", "HOSPITAL_DISTRICT")
    print(f" -> Standard Route to Hospital: {normal_route['path']} (Est. Time: {normal_route['estimated_transit_time_min']} min)")

    print(" -> Simulating Flash Flood on primary bridge E1...")
    logistics.set_edge_blocked("E1", blocked=True)
    detour_route = router.compute_delivery_route("AMBULANCE_VAN_V1", "HOSPITAL_DISTRICT")
    print(f" -> Dynamically Rerouted Path : {detour_route['path']} (Est. Time: {detour_route['estimated_transit_time_min']} min)")
    logistics.set_edge_blocked("E1", blocked=False)  # reset for subsequent tests

    # =========================================================================
    # STEP 3: Constraint Satisfaction Problem (CSP) & Task Allocation
    # =========================================================================
    print_header("Constraint Satisfaction Problem (CSP) & Infeasibility Audit")

    csp_solver = ReliefKitchenCSP(
        workstations=grid.workstations,
        agents=list(grid.agents.values()),
        recipes=recipes,
        pantry_inventory={"red_lentils_g": 5000, "mixed_vegetables_g": 6000, "clean_water_ml": 20000}
    )

    valid_orders = [
        MealOrder(
            order_id="ORD_HOSPITAL_01",
            destination="HOSPITAL_DISTRICT",
            meal_type="diabetic_friendly_porridge",
            quantity=80,
            urgency_level="critical",
            deadline_min=60.0
        ),
        MealOrder(
            order_id="ORD_SHELTER_02",
            destination="SHELTER_COASTAL_1",
            meal_type="high_energy_lentil_stew",
            quantity=150,
            urgency_level="high",
            deadline_min=90.0
        )
    ]

    tasks, diagnosis = csp_solver.diagnose_and_solve(valid_orders)
    print(f" -> Feasible Schedule Found? {diagnosis.is_feasible}")
    print(f" -> Total Scheduled Operations: {len(tasks)}")
    for t in tasks[:4]:
        print(f"    * [{t.order_id}] {t.name:<32} at {t.assigned_resource} by {t.assigned_agent} (Time: {t.start_time_min}m - {t.end_time_min}m)")

    print("\n3.1 Automated Infeasibility Diagnosis (Over-Constrained Order):")
    impossible_orders = [
        MealOrder(
            order_id="ORD_IMPOSSIBLE_03",
            destination="CAMP_ELEVATED_3",
            meal_type="high_energy_lentil_stew",
            quantity=100,
            urgency_level="medium",
            deadline_min=1.0  # Impossible deadline of 1 minute!
        )
    ]
    _, imp_diagnosis = csp_solver.diagnose_and_solve(impossible_orders)
    print(f" -> Infeasibility Detected? {not imp_diagnosis.is_feasible}")
    for ord_id, cause in imp_diagnosis.root_causes.items():
        print(f"    * Root Cause Diagnosis for {ord_id}: {cause}")

    # =========================================================================
    # STEP 4: Bayesian Uncertainty & Risk Management
    # =========================================================================
    print_header("Bayesian Belief Updating & Risk-Aware Contingencies")

    bayes_engine = BayesianReliefReasoningEngine()
    print(f" -> Initial Belief P(Stove S1 Healthy): {bayes_engine.equipment_beliefs['S1']:.2f}")

    print(" -> Telemetry sensor detects anomalous thermal spike on Stove S1...")
    updated_p = bayes_engine.update_equipment_belief("S1", sensor_warning=True)
    print(f" -> Posterior Belief via Bayes' Rule P(S1 Healthy | Warning): {updated_p:.2f}")

    print("\n4.1 Inventory Uncertainty Tracking (Leakage in Rice Warehouse):")
    bayes_engine.register_inventory_observation("polished_rice_g", recorded_quantity=800.0, storage_risk_event="water_leakage")
    rice_belief = bayes_engine.inventory_beliefs["polished_rice_g"]
    print(f" -> Recorded Stock: {rice_belief['recorded_qty']}g | Expected Usable: {rice_belief['expected_usable_qty']}g ({rice_belief['status']})")

    print("\n4.2 Risk-Aware Order Contingency Assessment:")
    risk_assessment = bayes_engine.assess_order_risk(
        order_id="ORD_HOSPITAL_01",
        meal_type="diabetic_friendly_porridge",
        quantity=80,
        destination="HOSPITAL_DISTRICT",
        urgency="critical",
        route_flood_vulnerability=0.45,
        assigned_stove_id="S1"
    )
    print(f" -> Target Destination: {risk_assessment.destination} ({risk_assessment.urgency})")
    print(f" -> Joint Success Probability P(Success): {risk_assessment.joint_success_probability * 100:.1f}%")
    print(f" -> Risk Classification: {risk_assessment.risk_level.upper()}")
    print(f" -> Actionable Contingency: {risk_assessment.recommended_contingency}")

    print_header("Demonstration Completed Successfully")


if __name__ == "__main__":
    run_milestone_demo()
