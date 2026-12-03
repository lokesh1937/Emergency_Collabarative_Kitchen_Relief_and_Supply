# Collaborative Emergency Kitchen and Relief-Supply System

A multi-agent planning, scheduling, probabilistic reasoning, reinforcement learning, and generative AI decision-support system for coordinating emergency meal preparation and humanitarian relief distribution under equipment failures, corridor bottlenecks, and flood disruptions.

## Overview

In disaster response scenarios such as cyclones and floods, centralized field kitchens must prepare specialized meals (for trauma hospitals, evacuation shelters, and remote relief camps) under tight spatial contention and uncertain field telemetry. This system coordinates:

1. **Multi-Agent Path Finding (MAPF)** in tight kitchen corridors using Time-Space A* with vertex and edge-swap collision avoidance.
2. **Relief Road Logistics Routing** using Dijkstra shortest-path search with dynamic detour computation when primary bridges or roads are flooded.
3. **Constraint Satisfaction Scheduling (CSP)** for interleaving meal preparation tasks across workstations and agents, with automated root-cause infeasibility diagnosis.
4. **Bayesian Uncertainty Reasoning** to update equipment reliability beliefs from noisy thermal telemetry, estimate usable inventory under storage leakage, and compute joint mission success probabilities.
5. **Cooperative Multi-Agent Reinforcement Learning (MARL)** using a Value Decomposition Network (VDN) in PyTorch alongside rule-based heuristic baselines.
6. **Grounded Generative AI Briefings** using Groq (`llama-3.1-8b-instant`) with a deterministic template fallback to translate live mathematical telemetry into concise operational advisories.

## Grounding and Datasets

All scenario specifications in `data/` are grounded in open humanitarian standards and spatial benchmarks:

- **Nutritional & Dietary Profiles (`data/recipes.json`)**
  - [UN World Food Programme (WFP) Nutrition Standards](https://www.wfp.org/nutrition)
  - [The Sphere Handbook: Humanitarian Charter and Minimum Standards](https://www.spherestandards.org/handbook/)
  - [USDA FoodData Central](https://fdc.nal.usda.gov/)
- **Kitchen Layouts (`data/kitchen_layouts.json`)**
  - [Overcooked-AI Spatial Layouts & Sprite Atlases](https://github.com/HumanCompatibleAI/overcooked_ai)
  - [Collab-Overcooked (Sun et al., EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.288/)
  - [Cooperative Cuisine (Schroeder et al., Frontiers in AI 2025)](https://doi.org/10.3389/frobt.2025.1532693)
- **Logistics Network & Scenarios (`data/relief_network.json`, `data/disaster_scenarios.json`)**
  - [OpenStreetMap (OSM)](https://www.openstreetmap.org/) and [Humanitarian OpenStreetMap Team (HOT)](https://www.hotosm.org/)
  - [Humanitarian Logistics Resource Allocation (Yu et al., Expert Systems with Applications 2021)](https://doi.org/10.1016/j.eswa.2021.114663)
  - [Humanitarian Data Exchange (HDX)](https://data.humdata.org/)

## Interface Architecture

### Web Dashboard (`run_app.py`)
- Built on **Starlette + Uvicorn** (ASGI) for sub-millisecond API responses.
- **2D Sprite Kitchen Simulation**: HTML5 Canvas renderer (`web/static/js/relief_kitchen_canvas.js`) using preloaded Overcooked sprite sheets (`chefs.png`, `terrain.png`, `objects.png`) with layered directional chef sprites, station timers, cooking progress indicators, and animated dispatch bay vehicles.
- **Structured Operations Layout**:
  - Top bar: System heading and live execution status.
  - Left column: Interactive 2D Kitchen Layout, playback controls (`Play`, `Pause`, `Reset`, speed controls), and per-agent state telemetry.
  - Top-right panel: Active Relief Orders, facility dispatch toggles, dynamic hazard toggles, and Bayesian risk & road routing summary.
  - Bottom-right panel: Planner / Policy mode selector and interleaved CSP agent schedule table.
  - Bottom full-width panel: Grounded GenAI Operations Inferences powered by Groq.

### CLI Execution (`scripts/demo.py` or `run_app.py --cli`)
- Outputs the full multi-step Time-Space A* kitchen trajectory with ASCII grid snapshots, road detours, CSP allocations, Bayesian belief updates, MARL benchmark metrics, and GenAI situation briefings directly to the terminal.

## Installation

Python 3.10 or later is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional Generative AI Configuration

Copy `.env.example` to `.env` and add a free Groq API key from [console.groq.com/keys](https://console.groq.com/keys):

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

If `GROQ_API_KEY` is omitted or offline, the system automatically switches to a deterministic grounded template generator.

## Usage

### Run the Web Dashboard
```powershell
python run_app.py
```
Open `http://localhost:8000` in a browser. Live simulation step logs are also printed to the server terminal.

### Run the Full CLI Demonstration
```powershell
python run_app.py --cli
```
Or directly via:
```powershell
python scripts/demo.py
```

### Train and Evaluate MARL Policies
```powershell
python -m src.rl.trainer
python scripts/evaluate_marl.py
```

### Run Automated Tests
```powershell
python tests/test_environment.py
python tests/test_modules_1_2_3.py
python tests/test_marl.py
```

## Repository Structure

```text
├── data/
│   ├── recipes.json                  # Nutritional & preparation step specs
│   ├── kitchen_layouts.json          # 2D grid layouts & workstation access points
│   ├── relief_network.json           # Logistics graph, edge flood risks & fleet
│   └── disaster_scenarios.json       # Benchmark hazard & demand-surge events
├── src/
│   ├── models/                       # Pydantic domain, grid & logistics models
│   ├── search_csp/                   # Time-Space A*, Dijkstra & CSP solver
│   ├── uncertainty/                  # Bayesian belief updating & risk assessment
│   ├── rl/                           # Kitchen gym env, baselines, VDN & trainer
│   ├── genai/                        # Groq XAI briefing & deterministic fallback
│   └── utils/                        # Typed JSON dataset loaders
├── web/
│   ├── templates/index.html          # Operations dashboard markup
│   └── static/
│       ├── css/style.css             # Dashboard styling
│       ├── js/relief_kitchen_canvas.js
│       ├── js/app.js                 # Frontend state & API client
│       └── sprites/                  # Preloaded Overcooked PNG/JSON sprite sheets
├── scripts/
│   ├── demo.py                       # Full CLI demonstration runner
│   ├── evaluate_marl.py              # Policy benchmark runner
│   └── download_sprites.py           # Sprite asset fetch utility
├── tests/
│   ├── test_environment.py
│   ├── test_modules_1_2_3.py
│   └── test_marl.py
├── run_app.py                        # ASGI server & CLI entrypoint
├── requirements.txt
├── .env.example
└── README.md
```
