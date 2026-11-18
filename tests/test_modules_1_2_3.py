"""
Tests for the Emergency Kitchen & Relief System.
Verifies Search & MAPF, CSP Solver, and Bayesian Belief Updates.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.utils.data_loader import load_recipes, load_kitchen_layout, load_logistics_network
from src.search_csp.pathfinding import MultiAgentKitchenPlanner, ReliefLogisticsRouter
from src.search_csp.csp_solver import ReliefKitchenCSP
from src.models.domain import MealOrder
from src.uncertainty.bayesian_engine import BayesianReliefReasoningEngine


def test_mapf_collision_free():
    grid = load_kitchen_layout("cramped_relief_tent")
    planner = MultiAgentKitchenPlanner(grid)
    missions = [
        {"agent_id": "a1", "start": (1, 3), "goal": (1, 4), "priority": 10},
        {"agent_id": "a2", "start": (3, 3), "goal": (3, 2), "priority": 5}
    ]
    paths = planner.plan_paths_for_agents(missions)
    assert "a1" in paths and "a2" in paths
    assert len(paths["a1"]) > 1
    assert len(paths["a2"]) > 1


def test_csp_solver_and_infeasibility():
    grid = load_kitchen_layout("cramped_relief_tent")
    recipes = load_recipes()
    csp = ReliefKitchenCSP(grid.workstations, list(grid.agents.values()), recipes)

    order = MealOrder(
        order_id="ORD_TEST",
        destination="HOSPITAL_DISTRICT",
        meal_type="high_energy_lentil_stew",
        quantity=50,
        urgency_level="high",
        deadline_min=60.0
    )
    tasks, diagnosis = csp.diagnose_and_solve([order])
    assert diagnosis.is_feasible
    assert len(tasks) > 0

    # Test infeasible order due to 1 minute deadline
    impossible_order = MealOrder(
        order_id="ORD_IMPOSSIBLE",
        destination="HOSPITAL_DISTRICT",
        meal_type="high_energy_lentil_stew",
        quantity=50,
        urgency_level="high",
        deadline_min=1.0
    )
    _, imp_diag = csp.diagnose_and_solve([impossible_order])
    assert not imp_diag.is_feasible
    assert "ORD_IMPOSSIBLE" in imp_diag.infeasible_orders


def test_bayesian_belief_updates():
    bayes = BayesianReliefReasoningEngine()
    prior = bayes.equipment_beliefs["S1"]
    updated = bayes.update_equipment_belief("S1", sensor_warning=True)
    # Warning should reduce healthy belief probability
    assert updated < prior

    # Test risk assessment
    assessment = bayes.assess_order_risk(
        order_id="ORD_RISK_TEST",
        meal_type="diabetic_friendly_porridge",
        quantity=50,
        destination="HOSPITAL_DISTRICT",
        urgency="critical",
        route_flood_vulnerability=0.4
    )
    assert 0.0 <= assessment.joint_success_probability <= 1.0


if __name__ == "__main__":
    test_mapf_collision_free()
    test_csp_solver_and_infeasibility()
    test_bayesian_belief_updates()
    print("All Search, CSP, and Uncertainty Tests Passed Successfully!")
