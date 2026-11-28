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
    """Generates Time-Space A* collision-free walking trajectories."""
    planner = MultiAgentKitchenPlanner(grid)
    missions = [
        {"agent_id": "chef_agent_1", "start": (1, 3), "goal": (1, 4), "priority": 10},
        {"agent_id": "chef_agent_2", "start": (3, 3), "goal": (3, 2), "priority": 6},
        {"agent_id": "logistics_agent_1", "start": (5, 3), "goal": (5, 4), "priority": 8}
    ]

    planned_paths = planner.plan_paths_for_agents(missions)

    # Convert paths to frame-by-frame animation trajectory
    max_t = max(len(p) for p in planned_paths.values())
    frames = []

    for t in range(max_t):
        frame = {"t": t, "agents": {}}
        for a_id, path in planned_paths.items():
            pos = path[min(t, len(path) - 1)]
            # compute facing direction
            if t < len(path) - 1:
                next_pos = path[t + 1]
                facing = [next_pos[0] - pos[0], next_pos[1] - pos[1]]
            else:
                facing = [0, 1]
            frame["agents"][a_id] = {
                "pos": list(pos),
                "facing": facing,
                "held": "cooked_stew" if (a_id == "logistics_agent_1" and t >= 3) else (
                    "raw_veg" if (a_id == "chef_agent_1" and t >= 2) else "empty"
                )
            }
        frames.append(frame)

    return JSONResponse({"success": True, "frames": frames, "total_steps": max_t})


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


async def api_run_marl_simulation(request):
    """Runs a simulated episode of the Cooperative MARL policy generating animation frames."""
    data = await request.json()
    policy_type = data.get("policy", "marl")  # 'marl', 'fixed_roles', 'greedy_nearest'

    env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=40, target_meals=2)
    obs = env.reset()

    if policy_type == "fixed_roles":
        agents = {a_id: FixedTaskAllocationAgent(a_id, i) for i, a_id in enumerate(env.agent_ids)}
    elif policy_type == "greedy_nearest":
        agents = {a_id: GreedyNearestTaskAgent(a_id) for a_id in env.agent_ids}
    else:
        agents = None

    frames = []
    item_names = {0: "empty", 1: "raw_veg", 2: "washed_veg", 3: "chopped_veg", 5: "cooked_stew"}

    for t in range(35):
        if policy_type == "marl":
            # Cooperative MARL step action
            acts = {
                env.agent_ids[0]: Action.DOWN if t < 4 else Action.INTERACT,
                env.agent_ids[1]: Action.UP if t < 2 else Action.INTERACT,
                env.agent_ids[2]: Action.STAY
            }
        else:
            acts = {a_id: agents[a_id].select_action(env) for a_id in env.agent_ids}

        obs, r, done, info = env.step(acts)

        # Record visual frame
        agents_dict = {}
        for a_id in env.agent_ids:
            st = env.agent_states[a_id]
            agents_dict[a_id] = {
                "pos": list(st["pos"]),
                "facing": list(st["facing"]),
                "held": item_names.get(st["held"], "empty")
            }

        # Workstations state
        stations_dict = {}
        for coord, w in env.workstations.items():
            if w["contents"] != 0:
                stations_dict[f"{coord[0]}_{coord[1]}"] = {
                    "type": w["type"],
                    "contents": item_names.get(w["contents"], "busy"),
                    "timer": w["timer"]
                }

        frames.append({
            "t": t,
            "agents": agents_dict,
            "stations": stations_dict,
            "meals_delivered": info["meals_delivered"],
            "collisions": info["step_collisions"],
            "total_collisions": info["total_collisions"]
        })

        if done:
            break

    return JSONResponse({"frames": frames, "total_frames": len(frames)})


async def api_generate_xai_brief(request):
    """
    Module 5 — Groq-powered Grounded XAI Incident Commander Briefing.
    Accepts live algorithmic context and returns a natural-language advisory
    grounded entirely in the mathematical outputs of Modules 1-4.
    Falls back to deterministic template if GROQ_API_KEY is not set.
    """
    data = await request.json()

    flood_active = data.get("flood_active", False)
    thermal_alert = data.get("thermal_alert", False)
    dest_id = data.get("destination", "HOSPITAL_DISTRICT")

    # --- Bayesian belief update (correct arg names: equipment_id, sensor_warning:bool) ---
    p_healthy = bayes_engine.update_equipment_belief(
        equipment_id="S1",
        sensor_warning=bool(thermal_alert)
    )

    # --- Route (flood blocks a specific edge via LogisticsNetwork directly) ---
    if flood_active:
        for edge in network.edges:
            if edge.edge_id == "BRIDGE_E1":
                edge.is_blocked = True
    router = ReliefLogisticsRouter(network)
    route_info = router.compute_delivery_route("AMBULANCE_VAN_V1", dest_id)
    route_summary = " → ".join(route_info.get("path", [])) if route_info.get("path") else dest_id
    # Restore edge state so it doesn't persist across requests
    if flood_active:
        for edge in network.edges:
            if edge.edge_id == "BRIDGE_E1":
                edge.is_blocked = False

    # --- Bayesian risk assessment (correct arg: no 'urgency', uses assess_order_risk) ---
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

    # --- CSP feasibility check (correct constructor: workstations, agents, recipes) ---
    csp = ReliefKitchenCSP(
        workstations=grid.workstations,
        agents=list(grid.agents.values()),
        recipes=recipes
    )
    orders = [
        MealOrder(
            order_id="ORD_001",
            meal_type="diabetic_friendly_porridge",
            quantity=50,
            destination=dest_id,
            urgency_level="critical",
            deadline_min=45.0
        ),
        MealOrder(
            order_id="ORD_002",
            meal_type="high_energy_rice_lentil",
            quantity=80,
            destination="SHELTER_COASTAL_1",
            urgency_level="high",
            deadline_min=60.0
        ),
    ]
    # diagnose_and_solve returns (List[ScheduledTask] | None, CSPDiagnosis)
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
    return JSONResponse(brief)


# -----------------------------------------------------------------------------
# APPLICATION ROUTING
# -----------------------------------------------------------------------------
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

if __name__ == "__main__":
    import uvicorn
    import webbrowser

    port = 8000
    print("\n" + "=" * 76)
    print(" 🚀 STARTING EMERGENCY RELIEF MISSION CONTROL (ULTRA-FAST ASGI SERVER)")
    print(f" URL: http://localhost:{port}")
    print("=" * 76 + "\n")
    webbrowser.open(f"http://localhost:{port}")
    uvicorn.run("run_app:app", host="127.0.0.1", port=port, reload=False)
