# Collaborative Emergency Kitchen and Relief-Supply System
**Project:** Emergency relief kitchen and supply coordination

## Description

A multi-agent AI system for coordinating kitchen operations, meal preparation, and relief distribution during disaster scenarios such as cyclones and earthquakes. The project combines search and path planning, constraint satisfaction, Bayesian uncertainty reasoning, multi-agent reinforcement learning, and generative AI advice under uncertain equipment, inventory, and road conditions.

## Grounding and Citations

Benchmark data is grounded in public humanitarian standards and published research to support reproducible evaluation without unstable external API dependencies.

### Emergency Nutrition

- [UN World Food Programme (WFP) Nutrition Standards](https://www.wfp.org/nutrition)
- [Sphere Humanitarian Charter and Minimum Standards](https://www.spherestandards.org/handbook/)
- [USDA FoodData Central](https://fdc.nal.usda.gov/) 

### Kitchen and Logistics Benchmarks

- [Collab-Overcooked](https://aclanthology.org/2025.emnlp-main.288/)
- [Overcooked-AI](https://github.com/HumanCompatibleAI/overcooked_ai)
- [Cooperative Cuisine](https://doi.org/10.3389/frobt.2025.1532693)
- [OpenStreetMap](https://www.openstreetmap.org/) and [Humanitarian OpenStreetMap Team](https://www.hotosm.org/)
- [Humanitarian Logistics Research](https://doi.org/10.1016/j.eswa.2021.114663)
- [Humanitarian Data Exchange](https://data.humdata.org/) 

## Features

### 1. Search and Constraint Satisfaction

- Time-space A* multi-agent pathfinding with collision avoidance.
- Dijkstra-based logistics routing with dynamic flood detours.
- Constraint satisfaction scheduling for kitchen resources and meal preparation.
- Automated infeasibility diagnosis.

### 2. Reasoning Under Uncertainty

- Bayesian equipment health updating.
- Inventory shrinkage and storage-risk tracking.
- Risk-aware delivery assessments and contingency recommendations.

### 3. Multi-Agent Reinforcement Learning

- Multi-agent kitchen simulation environment.
- Cooperative and baseline reinforcement-learning policies.
- Policy evaluation and collision tracking.

### 4. Generative AI Incident Advisories

- Groq-powered incident-command briefings.
- Advisories based on live search, scheduling, routing, and risk outputs.
- Deterministic fallback responses when no API key is configured.

### 5. Mission-Control Dashboards

- Interactive Streamlit dashboard.
- Fast HTML, CSS, JavaScript, and ASGI mission-control interface.

## Progress

| Area | Status |
|---|---|
| Search and collision-free pathfinding |
| Logistics routing and flood detours | 
| CSP scheduling and infeasibility diagnosis | 
| Bayesian uncertainty reasoning | 
| Multi-agent reinforcement learning | 
| Generative AI incident advisories | 
| Streamlit dashboard | 
| ASGI mission-control dashboard | 
| Automated tests |

## Repository Structure

```text
data/
  recipes.json
  kitchen_layouts.json
  relief_network.json
  disaster_scenarios.json
src/
  models/
  search_csp/
  uncertainty/
  rl/
  genai/
  utils/
scripts/
  demo.py
tests/
  test_modules_1_2_3.py
ui/
  app.py
web/
  templates/
  static/
run_app.py
requirements.txt
README.md


## Installation

Python 3.10 or later is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create an optional local environment file for the generative AI module:

```text
GROQ_API_KEY=your_api_key
```

See `.env.example` for the environment format.

## Run the Terminal Demonstration

```powershell
python scripts/demo.py
```

## Run the Streamlit Dashboard

```powershell
streamlit run ui/app.py
```

## Run the ASGI Mission-Control Dashboard

```powershell
python run_app.py
```

The application is available at `http://localhost:8000`.