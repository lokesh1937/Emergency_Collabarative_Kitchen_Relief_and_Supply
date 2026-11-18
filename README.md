# Collaborative Emergency Kitchen and Relief-Supply System
**Course Project: Artificial Intelligence | Group 16**

A multi-agent AI system designed to coordinate kitchen operations, meal preparation, and relief distribution in dynamic disaster scenarios (cyclones, earthquakes) under high uncertainty, resource constraints, and equipment failures.

---

## 📌 Grounding & Literature Citations
To guarantee reproducible evaluation without relying on unstable external APIs or missing credentials, all benchmark data in `data/` is grounded in verified public standards:
* **Relief Recipes & Dietary Standards (`data/recipes.json`):**
  * [UN World Food Programme (WFP) Nutrition Standards](https://www.wfp.org/nutrition) (2,100 kcal standard emergency rations).
  * [The Sphere Handbook: Humanitarian Charter in Disaster Response](https://www.spherestandards.org/handbook/) (Standard relief macro proportions).
  * [USDA FoodData Central](https://fdc.nal.usda.gov/) (Nutritional macros, glycemic values, and allergen tags).
* **Kitchen Spatial Grids (`data/kitchen_layouts.json`):**
  * [Collab-Overcooked (Sun et al., EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.288/) (Benchmark for LLM/agent kitchen coordination).
  * [Overcooked-AI Benchmark (Carroll et al., NeurIPS 2019)](https://github.com/HumanCompatibleAI/overcooked_ai) (Spatial layout specifications).
  * [Cooperative Cuisine (Schröder et al., Frontiers in AI 2025)](https://doi.org/10.3389/frobt.2025.1532693) (Dynamic role and resource reassignment).
* **Relief Logistics Road Network (`data/relief_network.json`):**
  * [OpenStreetMap (OSM)](https://www.openstreetmap.org/) & [Humanitarian OpenStreetMap Team (HOT)](https://www.hotosm.org/) (Road network topologies, bridge connections, and transit times).
  * [Humanitarian Logistics Resource Allocation (Yu et al., Expert Systems with Applications 2021)](https://doi.org/10.1016/j.eswa.2021.114663) (Fairness, equity, and route vulnerability).
  * [Humanitarian Data Exchange (HDX by UN OCHA)](https://data.humdata.org/) (Disaster impact and shelter population datasets).
* **Disaster Scenarios (`data/disaster_scenarios.json`):** Dynamic benchmark events testing road floods, sudden demand surges (+80 people), and stove breakdowns.

---

## 🏛️ Implemented AI Modules (Phases 1 - 3 for Oct 31 Milestone)

### 1. Module 1: Search & Constraint Satisfaction
* **Time-Space $A^*$ Multi-Agent Path Finding (MAPF):** Finds collision-free trajectories for kitchen agents, avoiding both vertex collisions (occupying the same tile at time $t$) and edge collisions (swapping tiles at step $t \rightarrow t+1$).
* **Relief Road Logistics Routing:** Computes shortest transit routes to hospitals and shelters, dynamically calculating detours when roads are blocked by floodwaters or landslides.
* **CSP Task & Resource Allocator (`ReliefKitchenCSP`):** Schedules meal preparation across workstations, agents, and time slots while enforcing equipment capacity, worker availability, and order deadlines.
* **Automated Infeasibility Diagnosis:** When an order set is impossible to fulfill, automatically attributes the root cause to equipment outage, tight deadlines, staff saturation, or ingredient shortages.

### 2. Module 2: Planning (Partial-Order Planning & Dynamic Repair)
* **Partial-Order Causal Link (POCL) Planner:** Synthesizes plans with preconditions, effects, durations, and resource locks. Preserves concurrency so independent preparation activities execute in parallel.
* **Dynamic Sub-Graph Plan Repair:** When a stove or equipment fails mid-service, repairs only the affected sub-graph and reassigns tasks to functional stations, preserving all unaffected parallel tasks without recomputing from scratch.

### 3. Module 3: Reasoning Under Uncertainty
* **Bayesian Belief Updating:** Updates belief in equipment operational health $P(\text{Stove Healthy} \mid \text{Warning})$ upon receiving noisy sensor telemetry via Bayes' Rule.
* **Inventory Shrinkage Tracking:** Distinguishes confirmed shortages, uncertain inventory estimates (e.g., from warehouse leaks), and predicted demand.
* **Risk-Aware Decision Support:** Computes joint success probability $P(\text{Success}) = P(\text{Inventory}) \cdot P(\text{Equipment}) \cdot P(\text{Route})$ and triggers actionable contingency plans for vulnerable medical orders.

---

## 📂 Repository Structure
```text
├── data/
│   ├── recipes.json            # Grounded recipe benchmarks (WFP / USDA)
│   ├── kitchen_layouts.json    # 2D Grid layouts (Overcooked-AI)
│   ├── relief_network.json     # Delivery road graph & fleet (OSM / Yu et al.)
│   └── disaster_scenarios.json # Dynamic disaster events (floods, surges, failures)
├── src/
│   ├── models/                 # Domain, 2D Grid, and Logistics Graph models
│   ├── search_csp/             # Module 1: MAPF & CSP Allocation + Infeasibility Audit
│   │   ├── pathfinding.py
│   │   └── csp_solver.py
│   ├── planning/               # Module 2: Partial-Order Planner (POP) & Plan Repair
│   │   └── pop_planner.py
│   ├── uncertainty/            # Module 3: Bayesian Belief Network & Risk Assessment
│   │   └── bayesian_engine.py
│   └── utils/
│       └── data_loader.py      # Typed JSON loader
├── scripts/
│   ├── demo.py                 # Comprehensive Milestone Demo Runner
│   └── generate_benchmark_data.py
├── tests/
│   ├── test_environment.py     # Environment tests
│   └── test_modules_1_2_3.py   # Unit & integration tests for Modules 1, 2, and 3
├── ui/
│   └── app.py                  # Interactive Streamlit Web Dashboard
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run the Demonstration

### 1. Milestone Demonstration Script (Terminal)
Run the automated demonstration covering all three modules:
```powershell
python scripts/demo.py
```

### 2. Interactive Streamlit Web Dashboard
Launch the interactive web visualization:
```powershell
streamlit run ui/app.py
```

### 3. Run All Automated Tests
```powershell
python tests/test_modules_1_2_3.py
```
