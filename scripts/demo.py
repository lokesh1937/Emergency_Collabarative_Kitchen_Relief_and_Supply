"""
Collaborative Emergency Kitchen and Relief-Supply System
End-to-End CLI Demonstration

Demonstrates:
  1. Time-Space A* Multi-Agent Path Finding (MAPF) & Kitchen Workflow Simulation
  2. Dijkstra Road Network Routing & Dynamic Flood Detours
  3. CSP Task Allocation & Infeasibility Diagnosis
  4. Bayesian Belief Updating & Joint Risk Assessment
  5. Cooperative MARL Policy Execution
  6. Generative AI Operations Briefing (Groq + Deterministic Fallback)
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.utils.data_loader import (
    load_recipes,
    load_kitchen_layout,
    load_logistics_network,
    load_disaster_scenarios,
)
from src.search_csp.pathfinding import MultiAgentKitchenPlanner, ReliefLogisticsRouter
from src.search_csp.csp_solver import ReliefKitchenCSP
from src.models.domain import MealOrder
from src.uncertainty.bayesian_engine import BayesianReliefReasoningEngine
from src.rl.kitchen_env import MultiAgentKitchenEnv
from src.rl.evaluator import evaluate_policy
from src.rl.marl_agents import CooperativeVDNTeam
from src.genai.groq_advisor import generate_xai_brief


def print_header(title: str):
    print("\n" + "=" * 78)
    print(f" {title.upper()}")
    print("=" * 78)


def render_ascii_kitchen(base_grid, agents_state: dict) -> str:
    """Renders a compact 7x7 ASCII view of the kitchen with live agent markers."""
    rows = [list(row) for row in base_grid]
    tag_map = {
        "chef_agent_1": "1",
        "chef_agent_2": "2",
        "logistics_agent_1": "3",
    }
    for a_id, info in agents_state.items():
        r, c = info["pos"]
        rows[r][c] = tag_map.get(a_id, "A")
    return "\n".join("    " + " ".join(row) for row in rows)


def run_milestone_demo():
    print_header("Emergency Relief Kitchen & Logistics System - CLI Output")

    # 1. Environment & Data Loading
    recipes = load_recipes()
    grid = load_kitchen_layout("cramped_relief_tent")
    logistics = load_logistics_network()
    load_disaster_scenarios()

    print(f"\n[Data] Recipes: {len(recipes)} | Grid: {grid.height}x{grid.width} ({len(grid.workstations)} stations) | Road Nodes: {len(logistics.nodes)}")

    # 2. Time-Space A* Full Kitchen Simulation + Road Detour
    print_header("1. Time-Space A* Multi-Agent Kitchen Trajectory")
    mapf_planner = MultiAgentKitchenPlanner(grid)
    workflow = mapf_planner.simulate_kitchen_workflow(target_meals=2, max_steps=80)
    frames = workflow["frames"]
    print(f" -> Completed {workflow['meals_delivered']}/2 meals in {workflow['total_steps'] - 1} steps | Total Collisions: {workflow['total_collisions']}")

    sample_steps = [0, 10, 25, 40, len(frames) - 1]
    seen = set()
    for idx in sample_steps:
        if 0 <= idx < len(frames) and idx not in seen:
            seen.add(idx)
            f = frames[idx]
            print(f"\n  [t={f['t']:2d}] Meals={f['meals_delivered']}/{f['target_meals']} | Collisions={f['total_collisions']}")
            for a_id, st in f["agents"].items():
                print(f"    {a_id:<18} pos={st['pos']} held={st['held']:<12} action={st['action']}")
            print(render_ascii_kitchen(grid.grid, f["agents"]))

    print_header("2. Relief Road Logistics & Flood Detour (Dijkstra)")
    router = ReliefLogisticsRouter(logistics)
    normal_route = router.compute_delivery_route("AMBULANCE_VAN_V1", "HOSPITAL_DISTRICT")
    print(f" -> Nominal Route : {' -> '.join(normal_route['path'])} ({normal_route['estimated_transit_time_min']} min)")
    logistics.set_edge_blocked("E1", blocked=True)
    detour_route = router.compute_delivery_route("AMBULANCE_VAN_V1", "HOSPITAL_DISTRICT")
    print(f" -> Flood Detour  : {' -> '.join(detour_route['path'])} ({detour_route['estimated_transit_time_min']} min)")
    logistics.set_edge_blocked("E1", blocked=False)

    # 3. CSP Scheduling & Infeasibility Audit
    print_header("3. CSP Task Allocation & Infeasibility Diagnosis")
    csp_solver = ReliefKitchenCSP(
        workstations=grid.workstations,
        agents=list(grid.agents.values()),
        recipes=recipes,
        pantry_inventory={"red_lentils_g": 5000, "mixed_vegetables_g": 6000, "clean_water_ml": 20000}
    )
    valid_orders = [
        MealOrder(
            order_id="ORD_HOSP",
            destination="HOSPITAL_DISTRICT",
            meal_type="diabetic_friendly_porridge",
            quantity=80,
            urgency_level="critical",
            deadline_min=60.0
        ),
        MealOrder(
            order_id="ORD_SHELT",
            destination="SHELTER_COASTAL_1",
            meal_type="high_energy_lentil_stew",
            quantity=150,
            urgency_level="high",
            deadline_min=90.0
        )
    ]
    tasks, diagnosis = csp_solver.diagnose_and_solve(valid_orders)
    print(f" -> Feasible: {diagnosis.is_feasible} | Scheduled Operations: {len(tasks)}")
    for t in tasks[:6]:
        print(f"    [{t.order_id}] {t.name:<30} | {t.assigned_resource:<4} | {t.assigned_agent:<18} | {t.start_time_min}m-{t.end_time_min}m")

    impossible_orders = [
        MealOrder(
            order_id="ORD_LATE",
            destination="CAMP_ELEVATED_3",
            meal_type="high_energy_lentil_stew",
            quantity=100,
            urgency_level="medium",
            deadline_min=1.0
        )
    ]
    _, imp_diagnosis = csp_solver.diagnose_and_solve(impossible_orders)
    print(f" -> Infeasibility Diagnosis Active: {not imp_diagnosis.is_feasible}")
    for ord_id, cause in imp_diagnosis.root_causes.items():
        print(f"    [{ord_id}] {cause}")

    # 4. Bayesian Uncertainty
    print_header("4. Bayesian Belief Updating & Risk Assessment")
    bayes_engine = BayesianReliefReasoningEngine()
    prior_s1 = bayes_engine.equipment_beliefs["S1"]
    post_s1 = bayes_engine.update_equipment_belief("S1", sensor_warning=True)
    print(f" -> Stove S1 Health Belief: Prior={prior_s1:.3f} -> Posterior(Warning)={post_s1:.4f}")

    bayes_engine.register_inventory_observation("polished_rice_g", recorded_quantity=800.0, storage_risk_event="water_leakage")
    rice_belief = bayes_engine.inventory_beliefs["polished_rice_g"]
    print(f" -> Inventory Belief (Rice): Recorded={rice_belief['recorded_qty']}g -> Expected Usable={rice_belief['expected_usable_qty']}g ({rice_belief['status']})")

    assessment = bayes_engine.assess_order_risk(
        order_id="ORD_HOSP",
        meal_type="diabetic_friendly_porridge",
        quantity=80,
        destination="HOSPITAL_DISTRICT",
        urgency="critical",
        route_flood_vulnerability=0.45,
        assigned_stove_id="S1"
    )
    print(f" -> Joint Mission P(Success): {assessment.joint_success_probability * 100:.1f}% | Risk={assessment.risk_level}")
    if assessment.recommended_contingency:
        print(f" -> Contingency: {assessment.recommended_contingency}")

    # 5. MARL Baseline Comparison
    print_header("5. Multi-Agent RL vs Baselines (Evaluation)")
    eval_env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=60, target_meals=2)
    fixed_res = evaluate_policy(eval_env, "fixed_roles", num_episodes=2)
    greedy_res = evaluate_policy(eval_env, "greedy_nearest", num_episodes=2)
    marl_team = CooperativeVDNTeam(eval_env.agent_ids, eval_env.obs_dim)
    try:
        marl_team.load_models()
    except Exception:
        pass
    marl_res = evaluate_policy(eval_env, "marl", marl_team=marl_team, num_episodes=2)
    for res_row in [fixed_res, greedy_res, marl_res]:
        print(
            f" -> {res_row['policy']:<16} | Completion={res_row['completion_rate_pct']:>5.1f}% "
            f"| AvgSteps={res_row['avg_steps']:>5.1f} | AvgCollisions={res_row['avg_collisions']:>5.1f}"
        )

    # 6. Generative AI Operations Briefing
    print_header("6. Generative AI Operations Briefing (Module 5)")
    brief = generate_xai_brief({
        "meals_delivered": workflow["meals_delivered"],
        "target_meals": 2,
        "total_collisions": workflow["total_collisions"],
        "policy_type": "marl",
        "joint_success_prob": assessment.joint_success_probability,
        "stove_healthy_prob": post_s1,
        "route_summary": " -> ".join(detour_route["path"]),
        "flood_active": True,
        "thermal_alert": True,
        "csp_feasible": diagnosis.is_feasible,
        "csp_root_causes": [],
        "csp_tasks_count": len(tasks),
    })
    print(f" -> Source: {brief['source']} ({brief['model']}) | Status: {brief['ops_status']}")
    for sec in brief["sections"]:
        clean_h = sec["heading"].encode("ascii", "ignore").decode().strip()
        print(f"\n  [{clean_h}]")
        print(f"  {sec['text']}")

    print_header("CLI Demonstration Finished")


if __name__ == "__main__":
    run_milestone_demo()
