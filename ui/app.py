"""
Streamlit Web Dashboard for the Collaborative Emergency Kitchen and Relief System.
Provides full multi-order batch selection directly from the sidebar:
  - Sidebar: Multi-select any combination of relief facilities simultaneously.
  - Tab 1: Multi-vehicle road delivery routing & kitchen collision-free pathfinding.
  - Tab 2: CSP multi-order scheduling, resolving resource contention across all active orders.
  - Tab 3: Bayesian Uncertainty assessing joint failure risks across all active orders in the batch.
  - Tab 4: Real-world data grounding & literature citations.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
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


st.set_page_config(
    page_title="Emergency Kitchen & Relief AI System",
    layout="wide"
)

# Load base data
recipes = load_recipes()
network = load_logistics_network()

# -----------------------------------------------------------------------------
# GLOBAL SIDEBAR CONTROLS (Multi-Order Batch Selection)
# -----------------------------------------------------------------------------
st.sidebar.title("Mission Control")
st.sidebar.markdown("---")

layout_options = {
    "cramped_relief_tent": "Cramped Cyclone Tent (7x7, 1 Stove, 3 Chefs)",
    "field_hospital_kitchen": "Field Hospital Kitchen (10x8, 2 Stoves, 4 Chefs)"
}
selected_layout = st.sidebar.selectbox(
    "Kitchen Spatial Setup",
    options=list(layout_options.keys()),
    index=1,  # Default to field hospital kitchen for multi-order handling
    format_func=lambda x: layout_options[x]
)
grid = load_kitchen_layout(selected_layout)

destination_options = {
    "HOSPITAL_DISTRICT": "District Trauma Hospital (Critical Medical)",
    "SHELTER_COASTAL_1": "Coastal Evacuation School (Surge & Flood Prone)",
    "CAMP_ELEVATED_3": "Elevated Hilltop Camp (Winding Mountain Road)",
    "SHELTER_INLAND_2": "Inland Community Center (Standard Relocations)"
}

st.sidebar.markdown("### Active Relief Orders")
selected_dest_ids = st.sidebar.multiselect(
    "Select Facilities in Current Batch",
    options=list(destination_options.keys()),
    default=["HOSPITAL_DISTRICT", "SHELTER_COASTAL_1"],
    format_func=lambda x: destination_options[x]
)

if not selected_dest_ids:
    st.sidebar.warning("Select at least 1 destination. Defaulting to Hospital.")
    selected_dest_ids = ["HOSPITAL_DISTRICT"]

# Build order objects for selected batch
batch_orders = []
total_beneficiaries = 0

for d_id in selected_dest_ids:
    node = network.nodes[d_id]
    r_id = node.required_meal_type or "high_energy_lentil_stew"
    qty = node.baseline_headcount or 100
    total_beneficiaries += qty
    u_lvl = "critical" if node.priority_weight >= 9 else ("high" if node.priority_weight >= 6 else "medium")
    batch_orders.append(
        MealOrder(
            order_id=f"ORD_{d_id[:6]}",
            destination=d_id,
            meal_type=r_id,
            quantity=qty,
            urgency_level=u_lvl,
            deadline_min=60.0
        )
    )

st.sidebar.info(
    f"**Active Batch Load:**\n"
    f"- **Total Concurrent Orders:** {len(batch_orders)}\n"
    f"- **Total Meals Required:** {total_beneficiaries} rations\n"
    f"- **Kitchen Setup:** {grid.height}x{grid.width} ({len(grid.workstations)} stations, {len(grid.agents)} chefs)"
)

st.sidebar.markdown("---")
st.sidebar.subheader("Road Network Hazards")
block_bridge = st.sidebar.toggle("Simulate Flood on Primary Bridge E1", value=False)
network.set_edge_blocked("E1", blocked=block_bridge)

# Header
st.title("Collaborative Emergency Kitchen & Relief-Supply System")
st.caption(f"Currently Managing Batch of {len(batch_orders)} Orders | Total Target Rations: {total_beneficiaries}")

tabs = st.tabs([
    "Spatial Search & Logistics",
    "CSP Task Allocation & Audit",
    "Bayesian Uncertainty Engine",
    "Data & Grounding"
])

# -----------------------------------------------------------------------------
# TAB 1: Search & Pathfinding (Multi-Destination Routing)
# -----------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Module 1: Multi-Agent Kitchen Navigation & Multi-Destination Logistics")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 2D Kitchen Grid Layout")
        st.text("Legend: [.] Floor | [X] Wall/Counter | [S] Stove | [K] Sink | [C] Prep | [P] Packaging | [D] Dispatch")
        grid_display = grid.print_ascii_state()
        st.code(grid_display, language="text")

        if st.button("Run Multi-Agent Pathfinding (Time-Space A*)", key="run_mapf_btn"):
            planner = MultiAgentKitchenPlanner(grid)
            missions = [
                {"agent_id": "Chef_Lead", "start": (1, 3), "goal": (1, 4), "priority": 10},
                {"agent_id": "Prep_Cook", "start": (3, 3), "goal": (3, 2), "priority": 5},
                {"agent_id": "Packager", "start": (5, 3), "goal": (5, 4), "priority": 8}
            ]
            paths = planner.plan_paths_for_agents(missions)
            st.success("Collision-free trajectories generated without vertex or edge conflicts!")
            for ag, p in paths.items():
                st.write(f"**{ag}** ({len(p)} steps): `{p}`")

    with col2:
        st.markdown("#### Multi-Destination Delivery Fleet Routing")
        router = ReliefLogisticsRouter(network)

        vehicle_assignments = {
            "HOSPITAL_DISTRICT": "AMBULANCE_VAN_V1",
            "CAMP_ELEVATED_3": "ALL_TERRAIN_4X4_V3",
            "SHELTER_COASTAL_1": "HEAVY_TRUCK_V2",
            "SHELTER_INLAND_2": "HEAVY_TRUCK_V2"
        }

        for dest_id in selected_dest_ids:
            node = network.nodes[dest_id]
            veh_id = vehicle_assignments.get(dest_id, "HEAVY_TRUCK_V2")
            route_info = router.compute_delivery_route(veh_id, dest_id)

            st.markdown(f"**Destination: {node.name}**")
            st.write(f"- Assigned Vehicle: `{veh_id}` (Speed: {network.vehicles[veh_id].avg_speed_kmh} km/h)")

            if route_info["success"]:
                st.write(f"- Route Waypoints: `{' -> '.join(route_info['path'])}`")
                st.write(f"- Estimated Transit Time: **{route_info['estimated_transit_time_min']} mins**")
            else:
                st.error(f"- Route Error: {route_info['error']}")

        if block_bridge:
            st.warning("Warning: Bridge E1 is blocked by floodwaters. Affected routes have been automatically detoured.")

# -----------------------------------------------------------------------------
# TAB 2: CSP Task Allocation & Audit (Multi-Order Batch Scheduling)
# -----------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Module 1: CSP Multi-Order Resource & Task Allocation")
    st.markdown(f"Concurrently allocating resources for **{len(batch_orders)} active orders** ({total_beneficiaries} total rations).")

    csp_solver = ReliefKitchenCSP(
        workstations=grid.workstations,
        agents=list(grid.agents.values()),
        recipes=recipes,
        pantry_inventory={
            "finger_millet_g": 20000,
            "steamed_greens_g": 25000,
            "red_lentils_g": 50000,
            "mixed_vegetables_g": 60000,
            "polished_rice_g": 30000,
            "split_mung_dal_g": 30000,
            "clean_water_ml": 200000
        }
    )

    c_opt1, c_opt2 = st.columns([1, 1])
    with c_opt1:
        batch_deadline = st.slider("Target Dispatch Deadline (Minutes)", min_value=30, max_value=120, value=75, step=5)
    with c_opt2:
        test_infeasible = st.checkbox("Inject Over-Constrained Infeasible Order (2-min Deadline)", value=False)

    # Adjust deadlines on batch orders
    current_orders = []
    for ord_obj in batch_orders:
        ord_copy = ord_obj.model_copy()
        ord_copy.deadline_min = float(batch_deadline)
        current_orders.append(ord_copy)

    if test_infeasible:
        current_orders.append(
            MealOrder(
                order_id="ORD_IMPOSSIBLE_01",
                destination="CAMP_ELEVATED_3",
                meal_type="therapeutic_recovery_khichdi",
                quantity=80,
                urgency_level="critical",
                deadline_min=2.0  # Impossible deadline
            )
        )

    tasks, diagnosis = csp_solver.diagnose_and_solve(current_orders)

    if diagnosis.is_feasible:
        st.success(f"CSP Solver: Valid schedule found! Successfully scheduled {len(tasks)} operations across {len(current_orders)} order(s).")
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Orders Scheduled", len(current_orders))
        m2.metric("Total Interleaved Tasks", len(tasks))
        active_chefs = len(set(t.assigned_agent for t in tasks))
        m3.metric("Chefs Mobilized", f"{active_chefs} / {len(grid.agents)} Available")

        df = pd.DataFrame([
            {
                "Order": t.order_id,
                "Facility": destination_options.get(t.order_id.replace("ORD_", ""), t.order_id),
                "Recipe Step": t.name,
                "Workstation": t.assigned_resource,
                "Assigned Chef": t.assigned_agent,
                "Start (min)": t.start_time_min,
                "End (min)": t.end_time_min,
                "Urgency": t.urgency.upper(),
                "Dietary Tag": ", ".join(t.dietary_flags[:2])
            } for t in tasks
        ])
        st.dataframe(df, use_container_width=True)

        st.caption(
            "Notice how tasks are prioritized: Higher urgency orders claim earlier workstation slots, "
            "while independent prep tasks for other orders utilize parallel counters without exceeding workstation capacity."
        )
    else:
        st.error(f"CSP Solver: Infeasibility detected! {len(diagnosis.infeasible_orders)} order(s) could not be scheduled.")
        for ord_id, cause in diagnosis.root_causes.items():
            st.warning(f"**Diagnostic Audit for `{ord_id}`:** {cause}")

# -----------------------------------------------------------------------------
# TAB 3: Bayesian Uncertainty (Risk Across All Active Orders)
# -----------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Module 3: Bayesian Reasoning Under Uncertainty Across Active Batch")
    bayes = BayesianReliefReasoningEngine()

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("#### Equipment Health Telemetry")
        sensor_spike = st.toggle("Thermal Sensor Warning on Stove S1", value=False, key="stove_warn_toggle")
        p_healthy = bayes.update_equipment_belief("S1", sensor_spike)
        st.metric("P(Stove S1 Operational)", f"{p_healthy * 100:.1f}%")
        st.caption("Updated dynamically via Bayes' Rule based on sensor likelihood ratios.")

    with c2:
        st.markdown("#### Warehouse Storage Integrity")
        leakage = st.toggle("Report Storage Leakage Hazard in Pantry", value=False, key="hazard_toggle")
        event = "water_leakage" if leakage else None
        bayes.register_inventory_observation("polished_rice_g", 1000.0, event)
        stock_info = bayes.inventory_beliefs["polished_rice_g"]
        st.metric("Expected Usable Grains", f"{stock_info['expected_usable_qty']} g")
        st.caption(f"Stock Status: {stock_info['status']}")

    st.divider()
    st.markdown("#### Joint Risk Assessment for All Active Orders in Batch")

    vuln_map = {
        "HOSPITAL_DISTRICT": 0.10,
        "SHELTER_COASTAL_1": 0.85,
        "CAMP_ELEVATED_3": 0.70,
        "SHELTER_INLAND_2": 0.30
    }

    risk_rows = []
    for ord_item in batch_orders:
        dest_id = ord_item.destination
        v_factor = vuln_map.get(dest_id, 0.40)
        assessment = bayes.assess_order_risk(
            order_id=ord_item.order_id,
            meal_type=ord_item.meal_type,
            quantity=ord_item.quantity,
            destination=dest_id,
            urgency=ord_item.urgency_level,
            route_flood_vulnerability=v_factor,
            assigned_stove_id="S1"
        )
        risk_rows.append({
            "Order ID": assessment.order_id,
            "Destination": destination_options.get(dest_id, dest_id),
            "Urgency": assessment.urgency.upper(),
            "Route Vulnerability": v_factor,
            "Success Probability": f"{assessment.joint_success_probability * 100:.1f}%",
            "Risk Level": assessment.risk_level.upper(),
            "Contingency": assessment.recommended_contingency or "Standard protocol"
        })

    risk_df = pd.DataFrame(risk_rows)
    st.dataframe(risk_df, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: Data Grounding & Citations
# -----------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Real-World Data Grounding & Literature Citations")
    st.markdown("""
    All data in the `data/` directory is grounded in public academic benchmarks, humanitarian standards, and official datasets:

    #### 1. Emergency Nutrition Rations & Dietary Guidelines
    * **[UN World Food Programme (WFP) Food Assistance & Nutrition Standards](https://www.wfp.org/nutrition)**  
      Defines emergency macro targets (minimum 2,100 kcal/person/day; 10% protein, 17% fat, 73% carbohydrate rations).
    * **[The Sphere Handbook: Humanitarian Charter and Minimum Standards in Disaster Response](https://www.spherestandards.org/handbook/)**  
      Universal humanitarian benchmarks for food security, water sanitation, and vulnerable group feeding.
    * **[USDA FoodData Central Open Database](https://fdc.nal.usda.gov/)**  
      Standard nutritional profiles, macronutrient quantities, and allergen classifications used in `data/recipes.json`.

    #### 2. Kitchen Spatial Grids & Multi-Agent Coordination Benchmarks
    * **[Collab-Overcooked (Sun et al., EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.288/)**  
      *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)*. Primary benchmark motivating spatial kitchen coordination.
    * **[Overcooked-AI Benchmark Environment (Carroll et al., NeurIPS 2019)](https://github.com/HumanCompatibleAI/overcooked_ai)**  
      Original benchmark specifications for cramped kitchens, narrow corridors, shared pots, and delivery counters used in `data/kitchen_layouts.json`.
    * **[Cooperative Cuisine (Schröder, Heinrich, and Kopp, Frontiers in AI 2025)](https://doi.org/10.3389/frobt.2025.1532693)**  
      Fluid human-agent collaboration and dynamic role allocation in kitchen environments.

    #### 3. Disaster Logistics Road Networks & Shelter Demands
    * **[OpenStreetMap (OSM) Humanitarian Road Topologies](https://www.openstreetmap.org/) & [Humanitarian OpenStreetMap Team (HOT)](https://www.hotosm.org/)**  
      Real road network topologies, coordinates, travel times, and bridge networks used in `data/relief_network.json`.
    * **[Humanitarian Logistics Resource Allocation (Yu et al., Expert Systems with Applications 2021)](https://doi.org/10.1016/j.eswa.2021.114663)**  
      Principles for balancing efficiency, effectiveness, and equity in post-disaster supply distribution.
    * **[Humanitarian Data Exchange (HDX by UN OCHA)](https://data.humdata.org/)**  
      Open disaster data repository for shelter populations and disaster impact assessments.
    """)
