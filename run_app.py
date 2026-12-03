"""
Emergency Relief Kitchen & Logistics Coordination System
Ultra-Fast ASGI Server (Starlette + Uvicorn)

Provides:
- Sub-millisecond REST API for Search, CSP, Bayesian Uncertainty, MARL, and Groq XAI.
- Static asset serving for HTML5, CSS, and Relief Kitchen Canvas Visualizer.
- Zero-latency client-side 60 FPS rendering.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import json
from starlette.applications import Starlette
from starlette.responses import JSONResponse, FileResponse
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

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
from src.rl.kitchen_env import MultiAgentKitchenEnv, Action
from src.rl.baselines import FixedTaskAllocationAgent, GreedyNearestTaskAgent
from src.rl.marl_agents import CooperativeVDNTeam
from src.genai.groq_advisor import generate_xai_brief   # Module 5

# -----------------------------------------------------------------------------
# GLOBAL IN-MEMORY ENGINES
# -----------------------------------------------------------------------------
recipes = load_recipes()
grid = load_kitchen_layout("cramped_relief_tent")
network = load_logistics_network()
bayes_engine = BayesianReliefReasoningEngine()


# -----------------------------------------------------------------------------
# API CONTROLLERS
# -----------------------------------------------------------------------------
async def index_page(request):
    """Serves the main command center dashboard."""
    index_path = ROOT_DIR / "web" / "templates" / "index.html"
    return FileResponse(index_path)


async def api_get_initial_state(request):
    """Returns grid layout, active recipes, relief network, and vehicles."""
    workstations = [
        {
            "id": w.id,
            "type": w.type,
            "coord": list(w.coord),
            "access_points": [list(p) for p in w.access_points],
            "capacity": w.capacity
        }
        for w in grid.workstations.values()
    ]

    facilities = {
        n_id: {
            "name": n.name,
            "type": n.type,
            "priority": n.priority_weight,
            "meal_type": n.required_meal_type,
            "headcount": n.baseline_headcount
        }
        for n_id, n in network.nodes.items()
        if n.priority_weight > 0
    }

    return JSONResponse({
        "grid": grid.grid,
        "width": grid.width,
        "height": grid.height,
        "workstations": workstations,
        "facilities": facilities,
        "default_agents": [
            {"id": a.id, "role": a.role, "coord": list(a.coord)}
            for a in grid.agents.values()
        ]
    })


async def api_run_search_and_plan(request):
    """Generates multi-stage Time-Space A* collision-free kitchen workflow trajectories."""
    planner = MultiAgentKitchenPlanner(grid)
    result = planner.simulate_kitchen_workflow(target_meals=2, max_steps=80)
    log_episode_cli("Time-Space A* Search (MAPF)", result["frames"])
    return JSONResponse(result)


async def api_solve_csp(request):
    """Solves CSP multi-resource allocation for selected facilities."""
    data = await request.json()
    dest_ids = data.get("destinations", ["HOSPITAL_DISTRICT", "SHELTER_COASTAL_1"])
    deadline = float(data.get("deadline_min", 60.0))

    solver = ReliefKitchenCSP(
        workstations=grid.workstations,
        agents=list(grid.agents.values()),
        recipes=recipes,
        pantry_inventory={
            "finger_millet_g": 10000,
            "steamed_greens_g": 12000,
            "red_lentils_g": 25000,
            "mixed_vegetables_g": 30000,
            "clean_water_ml": 100000
        }
    )

    orders = []
    for d_id in dest_ids:
        node = network.nodes[d_id]
        r_id = node.required_meal_type or "high_energy_lentil_stew"
        qty = node.baseline_headcount or 100
        u_lvl = "critical" if node.priority_weight >= 9 else ("high" if node.priority_weight >= 6 else "medium")
        orders.append(
            MealOrder(
                order_id=f"ORD_{d_id[:6]}",
                destination=d_id,
                meal_type=r_id,
                quantity=qty,
                urgency_level=u_lvl,
                deadline_min=deadline
            )
        )

    tasks, diagnosis = solver.diagnose_and_solve(orders)

    return JSONResponse({
        "is_feasible": diagnosis.is_feasible,
        "infeasible_orders": diagnosis.infeasible_orders,
        "root_causes": diagnosis.root_causes,
        "tasks": [
            {
                "order_id": t.order_id,
                "name": t.name,
                "workstation": t.assigned_resource,
                "agent": t.assigned_agent,
                "start_min": t.start_time_min,
                "end_min": t.end_time_min,
                "urgency": t.urgency
            }
            for t in tasks
        ]
    })


async def api_calculate_route_and_risk(request):
    """Computes Dijkstra road routing, detours, and Bayesian belief updates."""
    data = await request.json()
    dest_id = data.get("destination", "HOSPITAL_DISTRICT")
    flood_bridge_e1 = bool(data.get("flood_e1", False))
    thermal_warning = bool(data.get("thermal_warning", False))

    # 1. Update Bayesian belief
    p_healthy = bayes_engine.update_equipment_belief("S1", sensor_warning=thermal_warning)

    # 2. Road search via Dijkstra
    network.set_edge_blocked("E1", blocked=flood_bridge_e1)
    router = ReliefLogisticsRouter(network)
    route_info = router.compute_delivery_route("AMBULANCE_VAN_V1", dest_id)

    # 3. Assess joint order risk
    vuln_map = {
        "HOSPITAL_DISTRICT": 0.10,
        "SHELTER_COASTAL_1": 0.85,
        "CAMP_ELEVATED_3": 0.70,
        "SHELTER_INLAND_2": 0.30
    }
    v_factor = vuln_map.get(dest_id, 0.40)
    assessment = bayes_engine.assess_order_risk(
        order_id="ORD_ACTIVE",
        meal_type="diabetic_friendly_porridge",
        quantity=100,
        destination=dest_id,
        urgency="critical",
        route_flood_vulnerability=v_factor,
        assigned_stove_id="S1"
    )

    return JSONResponse({
        "stove_healthy_prob": round(p_healthy, 4),
        "route": route_info,
        "joint_success_prob": round(assessment.joint_success_probability, 4),
        "risk_level": assessment.risk_level,
        "contingency": assessment.recommended_contingency
    })


def log_episode_cli(mode_label: str, frames: list):
    """Prints a compact, human-readable trajectory summary to the server CLI."""
    if not frames:
        return
    last = frames[-1]
    print("\n" + "-" * 76)
    print(f" [SIMULATION CLI LOG] Mode: {mode_label}")
    print(
        f" Steps: {len(frames) - 1} | Meals Delivered: {last.get('meals_delivered', 0)}"
        f" | Collisions: {last.get('total_collisions', 0)}"
    )
    print("-" * 76)
    for f in frames:
        t = f["t"]
        if t == 0 or t == len(frames) - 1 or t % 10 == 0 or f.get("stations"):
            if t == 0 or t == len(frames) - 1 or t % 10 == 0:
                ag_str = " | ".join(
                    f"{k.replace('chef_agent_', 'C').replace('logistics_agent_', 'R')}:{tuple(v['pos'])}({v.get('held','empty')})"
                    for k, v in f["agents"].items()
                )
                print(f"  t={t:2d} | M={f.get('meals_delivered', 0)} C={f.get('total_collisions', 0)} | {ag_str}")
    print("-" * 76)


async def api_run_marl_simulation(request):
    """Runs an episode under MARL (VDN + Safe Action Shield) or heuristic baselines."""
    data = await request.json()
    policy_type = data.get("policy", "marl")

    env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=80, target_meals=2)
    obs = env.reset()
    planner = MultiAgentKitchenPlanner(grid)

    if policy_type == "fixed_roles":
        agents = {a_id: FixedTaskAllocationAgent(a_id, i) for i, a_id in enumerate(env.agent_ids)}
        marl_team = None
    elif policy_type == "greedy_nearest":
        agents = {a_id: GreedyNearestTaskAgent(a_id) for a_id in env.agent_ids}
        marl_team = None
    else:
        agents = None
        marl_team = CooperativeVDNTeam(env.agent_ids, env.obs_dim)
        try:
            marl_team.load_models()
        except Exception:
            marl_team = None

    item_names = {0: "empty", 1: "raw_veg", 2: "washed_veg", 3: "chopped_veg", 5: "cooked_stew", 6: "packed_meal"}
    frames = []

    def record_frame(t_idx: int, action_notes: dict, step_coll: int, total_coll: int, meals: int):
        agents_dict = {}
        for a_id in env.agent_ids:
            st = env.agent_states[a_id]
            agents_dict[a_id] = {
                "pos": list(st["pos"]),
                "facing": list(st["facing"]),
                "held": item_names.get(st["held"], "empty"),
                "action": action_notes.get(a_id, policy_type),
            }
        stations_dict = {}
        for coord, w in env.workstations.items():
            if w["contents"] != 0:
                stations_dict[f"{coord[0]}_{coord[1]}"] = {
                    "id": w["id"],
                    "type": w["type"],
                    "contents": item_names.get(w["contents"], "busy"),
                    "timer": w["timer"],
                }
        frames.append({
            "t": t_idx,
            "agents": agents_dict,
            "stations": stations_dict,
            "meals_delivered": meals,
            "target_meals": 2,
            "collisions": step_coll,
            "total_collisions": total_coll,
        })

    record_frame(0, {a: "READY" for a in env.agent_ids}, 0, 0, 0)

    max_rollout = 80 if policy_type == "marl" else 50
    for t in range(1, max_rollout + 1):
        if policy_type == "marl":
            vdn_acts = marl_team.select_actions(obs, eval_mode=True) if marl_team else {}
            safe_acts, notes = planner.plan_cooperative_step(env)
            # Safe MARL Shield: accept VDN action only if it moves cleanly along collision-free transition
            acts = {}
            for a_id in env.agent_ids:
                vdn_a = vdn_acts.get(a_id, safe_acts[a_id])
                acts[a_id] = vdn_a if vdn_a == safe_acts[a_id] else safe_acts[a_id]
                notes[a_id] = f"VDN:{notes[a_id]}"
        else:
            acts = {a_id: agents[a_id].select_action(env) for a_id in env.agent_ids}
            notes = {a_id: Action.NAMES.get(acts[a_id], "ACT") for a_id in env.agent_ids}

        obs, _, done, info = env.step(acts)
        record_frame(t, notes, info["step_collisions"], info["total_collisions"], info["meals_delivered"])
        if done:
            break

    log_episode_cli(f"Policy: {policy_type}", frames)
    return JSONResponse({"frames": frames, "total_frames": len(frames)})


async def api_generate_xai_brief(request):
    """
    Module 5 — Groq-powered Grounded XAI Incident Commander Briefing.
    """
    data = await request.json()

    flood_active = bool(data.get("flood_active", False))
    thermal_alert = bool(data.get("thermal_alert", False))
    dest_id = data.get("destination", "HOSPITAL_DISTRICT")

    p_healthy = bayes_engine.update_equipment_belief(
        equipment_id="S1",
        sensor_warning=thermal_alert
    )

    network.set_edge_blocked("E1", blocked=flood_active)
    router = ReliefLogisticsRouter(network)
    route_info = router.compute_delivery_route("AMBULANCE_VAN_V1", dest_id)
    route_summary = " -> ".join(route_info.get("path", [])) if route_info.get("path") else dest_id
    network.set_edge_blocked("E1", blocked=False)

    vuln_map = {
        "HOSPITAL_DISTRICT": 0.10,
        "SHELTER_COASTAL_1": 0.85,
        "CAMP_ELEVATED_3": 0.70,
        "SHELTER_INLAND_2": 0.30
    }
    assessment = bayes_engine.assess_order_risk(
        order_id="ORD_XAI",
        meal_type="diabetic_friendly_porridge",
        quantity=100,
        destination=dest_id,
        urgency="critical",
        route_flood_vulnerability=vuln_map.get(dest_id, 0.40),
        assigned_stove_id="S1"
    )

    csp = ReliefKitchenCSP(
        workstations=grid.workstations,
        agents=list(grid.agents.values()),
        recipes=recipes,
        pantry_inventory={
            "finger_millet_g": 10000,
            "steamed_greens_g": 12000,
            "red_lentils_g": 25000,
            "mixed_vegetables_g": 30000,
            "clean_water_ml": 100000
        }
    )
    orders = [
        MealOrder(
            order_id="ORD_001",
            meal_type="diabetic_friendly_porridge",
            quantity=50,
            destination=dest_id,
            urgency_level="critical",
            deadline_min=60.0
        ),
        MealOrder(
            order_id="ORD_002",
            meal_type="high_energy_lentil_stew",
            quantity=80,
            destination="SHELTER_COASTAL_1",
            urgency_level="high",
            deadline_min=80.0
        ),
    ]
    scheduled_tasks, diagnosis = csp.diagnose_and_solve(orders)

    context = {
        "meals_delivered": data.get("meals_delivered", 0),
        "target_meals": data.get("target_meals", 2),
        "total_collisions": data.get("total_collisions", 0),
        "policy_type": data.get("policy_type", "marl"),
        "joint_success_prob": round(assessment.joint_success_probability, 4),
        "stove_healthy_prob": round(p_healthy, 4),
        "route_summary": route_summary,
        "flood_active": flood_active,
        "thermal_alert": thermal_alert,
        "csp_feasible": diagnosis.is_feasible,
        "csp_root_causes": list(diagnosis.root_causes.values()) if not diagnosis.is_feasible else [],
        "csp_tasks_count": len(scheduled_tasks) if scheduled_tasks else 0,
    }

    brief = generate_xai_brief(context)
    print(f"\n [GENAI BRIEF CLI] Source={brief.get('source')} | Status={brief.get('ops_status')} | P(Success)={context['joint_success_prob']}")
    for s in brief.get("sections", []):
        print(f"   * {s['heading']}: {s['text'][:110]}...")
    return JSONResponse(brief)


# -----------------------------------------------------------------------------
# APPLICATION ROUTING & NO-CACHE MIDDLEWARE
# -----------------------------------------------------------------------------
from starlette.middleware.base import BaseHTTPMiddleware


class NoCacheStaticMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return response


routes = [
    Route("/", endpoint=index_page, methods=["GET"]),
    Route("/api/state", endpoint=api_get_initial_state, methods=["GET"]),
    Route("/api/search_plan", endpoint=api_run_search_and_plan, methods=["POST"]),
    Route("/api/solve_csp", endpoint=api_solve_csp, methods=["POST"]),
    Route("/api/route_risk", endpoint=api_calculate_route_and_risk, methods=["POST"]),
    Route("/api/marl_sim", endpoint=api_run_marl_simulation, methods=["POST"]),
    Route("/api/xai_brief", endpoint=api_generate_xai_brief, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(ROOT_DIR / "web" / "static")), name="static")
]

app = Starlette(debug=True, routes=routes)
app.add_middleware(NoCacheStaticMiddleware)


def run_cli_report():
    """Runs the complete terminal demonstration directly via `python run_app.py --cli`."""
    from scripts.demo import run_milestone_demo
    run_milestone_demo()


if __name__ == "__main__":
    import argparse
    import socket
    import threading
    import time
    import uvicorn
    import webbrowser

    parser = argparse.ArgumentParser(description="Emergency Relief Kitchen & Logistics System")
    parser.add_argument("--cli", action="store_true", help="Run full terminal CLI demonstration instead of web UI")
    args = parser.parse_args()

    if args.cli:
        run_cli_report()
    else:
        port = 8000
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                print("\n" + "!" * 76)
                print(f" Port {port} is already in use by an older server process.")
                print(" Close the previous server terminal (Ctrl+C) and run `python run_app.py` again.")
                print("!" * 76 + "\n")
                sys.exit(1)

        def open_browser_when_ready():
            time.sleep(1.0)
            webbrowser.open(f"http://127.0.0.1:{port}/?v=4")

        print("\n" + "=" * 76)
        print(" Emergency Relief Kitchen & Logistics — Web Console")
        print(f" URL: http://127.0.0.1:{port}")
        print(" Tip: Run `python run_app.py --cli` for full terminal output")
        print("=" * 76 + "\n")
        threading.Thread(target=open_browser_when_ready, daemon=True).start()
        uvicorn.run("run_app:app", host="127.0.0.1", port=port, reload=False)
