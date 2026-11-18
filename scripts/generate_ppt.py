"""
Generate a professional 6-slide presentation for the Emergency Relief AI System.
Covers:
  Slide 1: Project Overview & Problem Statement
  Slide 2: Why This Approach? (Why Naive Heuristics & Standalone LLMs Fail)
  Slide 3: System Architecture & Data-Grounded Methodology
  Slide 4: Implemented AI Components - Search & CSP Scheduling
  Slide 5: Implemented AI Components - Bayesian Uncertainty & Mission Control
  Slide 6: Remaining Modules & Final Project Roadmap
"""

import sys
from pathlib import Path
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

OUTPUT_FILE = Path(__file__).resolve().parent.parent / "Emergency_Kitchen_Relief_AI_Progress.pptx"

# -----------------------------------------------------------------------------
# COLOR PALETTE (Modern Clean Dark Navy / Slate Theme)
# -----------------------------------------------------------------------------
BG_COLOR = RGBColor(11, 17, 32)        # Very dark navy #0B1120
CARD_BG = RGBColor(26, 36, 56)         # Deep slate blue card #1A2438
CARD_BORDER = RGBColor(51, 65, 85)     # Card border #334155
ACCENT_CYAN = RGBColor(56, 189, 248)   # Bright cyan #38BDF8
ACCENT_AMBER = RGBColor(251, 191, 36)  # Warm gold #FBBF24
ACCENT_GREEN = RGBColor(52, 211, 153)  # Emerald green #34D399
TEXT_WHITE = RGBColor(255, 255, 255)
TEXT_MUTED = RGBColor(148, 163, 184)   # Slate gray #94A3B8
TEXT_BODY = RGBColor(226, 232, 240)    # Soft white #E2E8F0

def set_slide_background(slide):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = BG_COLOR

def add_header(slide, title_text, category_tag="GROUP 16 | AI PROJECT PROGRESS"):
    # Category tag
    tag_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.4))
    tf_tag = tag_box.text_frame
    tf_tag.word_wrap = True
    p_tag = tf_tag.paragraphs[0]
    p_tag.text = category_tag.upper()
    p_tag.font.size = Pt(11)
    p_tag.font.bold = True
    p_tag.font.color.rgb = ACCENT_CYAN

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.7), Inches(0.8))
    tf_title = title_box.text_frame
    tf_title.word_wrap = True
    p_title = tf_title.paragraphs[0]
    p_title.text = title_text
    p_title.font.size = Pt(22)
    p_title.font.bold = True
    p_title.font.color.rgb = TEXT_WHITE

def create_card(slide, left, top, width, height, title, items, badge="", accent_color=ACCENT_CYAN):
    # Shape card
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.25)
    tf.margin_right = Inches(0.25)
    tf.margin_top = Inches(0.2)
    tf.margin_bottom = Inches(0.2)

    # Title paragraph
    p_title = tf.paragraphs[0]
    if badge:
        run_badge = p_title.add_run()
        run_badge.text = f"[{badge}] "
        run_badge.font.size = Pt(12)
        run_badge.font.bold = True
        run_badge.font.color.rgb = accent_color

    run_title = p_title.add_run()
    run_title.text = title
    run_title.font.size = Pt(14)
    run_title.font.bold = True
    run_title.font.color.rgb = TEXT_WHITE
    p_title.space_after = Pt(8)

    # Items
    for bold_prefix, text in items:
        p = tf.add_paragraph()
        p.space_after = Pt(6)
        
        run_bullet = p.add_run()
        run_bullet.text = "• "
        run_bullet.font.size = Pt(11)
        run_bullet.font.color.rgb = accent_color

        if bold_prefix:
            run_bold = p.add_run()
            run_bold.text = bold_prefix + " "
            run_bold.font.size = Pt(11)
            run_bold.font.bold = True
            run_bold.font.color.rgb = TEXT_WHITE

        run_text = p.add_run()
        run_text.text = text
        run_text.font.size = Pt(11)
        run_text.font.color.rgb = TEXT_BODY

def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # -------------------------------------------------------------------------
    # SLIDE 1: Project Overview & Real-World Stakes
    # -------------------------------------------------------------------------
    slide1 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide1)
    add_header(
        slide1,
        "Collaborative Emergency Kitchen & Relief-Supply System",
        category_tag="GROUP 16 | PROBLEM STATEMENT & PROJECT OVERVIEW"
    )

    create_card(
        slide1, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2),
        "The Disaster Relief Scenario",
        [
            ("Post-Disaster Environment:", "Following major disasters (cyclones, floods), temporary field kitchens must prepare hundreds of specialized meals under severe operational stress."),
            ("Multi-Stakeholder Demand:", "Trauma hospitals require strict diabetic-friendly rations; displaced families require high-energy, allergen-safe meals adhering to UN WFP standards."),
            ("Extreme Resource Contention:", "Cramped prep tents (7x7 grids), shared cooking stoves, limited workstations, and narrow corridors create immediate congestion and deadlocks."),
            ("Compounding Failures:", "Uncertain environments with appliance overheating, grain pantry water damage, and primary road causeways submerged by flash floods.")
        ],
        badge="SCENARIO",
        accent_color=ACCENT_AMBER
    )

    create_card(
        slide1, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2),
        "Core Project Objective & Computational Challenge",
        [
            ("System Goal:", "Engineer an autonomous multi-agent decision system coordinating kitchen preparation, task scheduling, and road delivery under dynamic disruptions."),
            ("Why It Is Not Simple Homework:", "Cannot be solved as disconnected homework problems or arbitrary scripts; requires an end-to-end mathematically grounded AI pipeline."),
            ("Key Computational Pillars:", "Integrates Multi-Agent Search, Constraint Satisfaction (CSP), and Probabilistic Bayesian Reasoning into a synchronized architecture."),
            ("Measurable Deliverables:", "Zero agent collisions in narrow spaces, provably feasible multi-resource schedules, automated infeasibility audits, and proactive risk contingencies.")
        ],
        badge="OBJECTIVE",
        accent_color=ACCENT_CYAN
    )

    # -------------------------------------------------------------------------
    # SLIDE 2: Why This Approach? (Why Naive & LLM Approaches Fail)
    # -------------------------------------------------------------------------
    slide2 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide2)
    add_header(
        slide2,
        "Why This Approach? Limitations of Naive & Standalone LLM Solutions",
        category_tag="GROUP 16 | DESIGN JUSTIFICATION"
    )

    create_card(
        slide2, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2),
        "Why Naive Heuristics Fail",
        [
            ("Greedy Nearest-Task Traps:", "Assigning agents to the nearest station creates severe corridor deadlocks and starves high-priority hospital meals of required stove capacity."),
            ("Rigid Static Scheduling:", "Pre-computed Gantt charts collapse instantly when a thermal alert hits a stove or flash floods block primary delivery bridges."),
            ("Capacity Blindness:", "Heuristics lack multi-resource interval overlap checking, causing simultaneous double-booking of chefs and physical equipment overloads."),
            ("Lack of Failure Diagnosis:", "When demands exceed resources, naive systems crash or fail silently with zero root-cause explanation for relief coordinators.")
        ],
        badge="HEURISTICS FAIL",
        accent_color=ACCENT_AMBER
    )

    create_card(
        slide2, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2),
        "Why Standalone LLMs Fail",
        [
            ("Spatial Blindness:", "LLMs predict tokens, not physics; they cannot model (x, y, t) space-time coordinates and hallucinate head-on agent collisions in tight corridors."),
            ("Combinatorial Math Incompetence:", "Scheduling multi-interval tasks across limited stoves is NP-hard; LLMs hallucinate overlapping hours and exceed physical stove capacities."),
            ("Probability Blindness:", "LLMs reason in black-and-white prose; they cannot perform exact Bayes' Rule updates to distinguish noisy sensor false alarms from real failures."),
            ("Latency & Medical Risks:", "1–5 second API latency is unusable in split-second kitchen operations; hallucinating recipe ingredients risks fatal allergic shocks in patients.")
        ],
        badge="LLMS ALONE FAIL",
        accent_color=RGBColor(248, 113, 113)  # Coral red
    )

    # -------------------------------------------------------------------------
    # SLIDE 3: System Architecture & Grounded Methodology
    # -------------------------------------------------------------------------
    slide3 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide3)
    add_header(
        slide3,
        "System Architecture & Real-World Data Grounding",
        category_tag="GROUP 16 | ARCHITECTURE & DATASETS"
    )

    create_card(
        slide3, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2),
        "Real-World Grounded Benchmarks (Zero Fake Data)",
        [
            ("Nutrition & Allergens:", "Derived from UN World Food Programme (WFP) 2,100 kcal emergency standards and USDA FoodData Central micronutrient/allergen databases."),
            ("Kitchen Spatial Layouts:", "Grounded in Overcooked-AI research benchmarks (Carroll et al. 2019), defining walkable corridors, counters, and workstation tiles."),
            ("Humanitarian Road Network:", "Constructed from OpenStreetMap (OSM) highway coordinates in coastal Odisha, India, capturing real distances, nodes, and flood vulnerability."),
            ("Evaluation Scenarios:", "Reproducible disaster test suites capturing flash floods, demand surges, and appliance breakdowns without hardcoded local paths.")
        ],
        badge="DATA GROUNDING",
        accent_color=ACCENT_GREEN
    )

    create_card(
        slide3, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2),
        "End-to-End Inter-Module Pipeline",
        [
            ("Input Pipeline:", "Multi-facility disaster orders (urgencies, headcounts, deadlines) stream into the central decision engine."),
            ("Bayesian Filtering -> CSP:", "Noisy equipment sensors update health beliefs via Bayes' Rule; degraded stoves are automatically avoided for critical medical orders."),
            ("Road Search -> Deadlines:", "Logistics router computes vehicle transit times and flood detours, feeding hard delivery time constraints into the scheduling solver."),
            ("CSP Allocator -> Kitchen A*:", "Solver outputs exact chef-to-station timelines; Time-Space A* translates them into collision-free walking trajectories in sub-milliseconds.")
        ],
        badge="DATA PIPELINE",
        accent_color=ACCENT_CYAN
    )

    # -------------------------------------------------------------------------
    # SLIDE 4: Implemented AI Components (Search & CSP Task Allocation)
    # -------------------------------------------------------------------------
    slide4 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide4)
    add_header(
        slide4,
        "Implemented Components: Multi-Agent Search & CSP Allocation",
        category_tag="GROUP 16 | CORE IMPLEMENTATION"
    )

    create_card(
        slide4, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2),
        "Multi-Agent Search & Road Routing (pathfinding.py)",
        [
            ("Time-Space A* Algorithm:", "Plans trajectories across 3D space-time (x, y, t) using prioritized reservations to prevent bottlenecks in narrow kitchen aisles."),
            ("Collision Prevention:", "Mathematically guarantees zero vertex collisions (two agents on one tile) and zero edge collisions (agents swapping adjacent tiles)."),
            ("Wait-Action Mechanics:", "Lower-priority agents yield and hold position for 1 time step to let chefs carrying hot pots pass safely."),
            ("Dynamic Road Detours:", "Dijkstra routing across the relief network; detects flooded bridges and reroutes vehicles via elevated bypasses in <1 ms.")
        ],
        badge="COMPONENT 1: SEARCH",
        accent_color=ACCENT_CYAN
    )

    create_card(
        slide4, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2),
        "CSP Task Scheduling & Infeasibility Audit (csp_solver.py)",
        [
            ("Priority Scheduling:", "Combines facility urgency weighting (Hospital=10, Shelter=6) with Earliest Deadline First (EDF) dispatch queues."),
            ("Physical Capacity Limits:", "Enforces stove pot capacities (max 2), sink limits (1), and chef exclusivity (agents never assigned to two tasks at once)."),
            ("Shared Pantry Ledger:", "Deducts grain, pulse, and clean water stocks across all concurrent orders, preventing resource exhaustion."),
            ("Automated Infeasibility Diagnosis:", "When an over-constrained order arrives, the auditor mathematically isolates root causes (e.g., prep time exceeds deadline) rather than crashing.")
        ],
        badge="COMPONENT 2: CSP",
        accent_color=ACCENT_AMBER
    )

    # -------------------------------------------------------------------------
    # SLIDE 5: Implemented AI Components (Bayesian Uncertainty & Dashboard)
    # -------------------------------------------------------------------------
    slide5 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide5)
    add_header(
        slide5,
        "Implemented Components: Bayesian Uncertainty & Mission Control",
        category_tag="GROUP 16 | REASONING & USER INTERFACES"
    )

    create_card(
        slide5, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2),
        "Bayesian Uncertainty Reasoning (bayesian_engine.py)",
        [
            ("Bayes' Rule Equipment Health:", "Calculates P(Stove Healthy | Warning). Updates prior belief (0.94) to 0.58 upon sensor thermal spikes based on sensor likelihoods."),
            ("Warehouse Shrinkage Tracking:", "Estimates usable grain quantities when storage leakage hazards occur, preventing cooking with ruined rations."),
            ("Joint Mission Success Probability:", "P(Success) = P(Equipment) x P(Inventory) x (1 - Route Flood Risk). Identifies high-risk dispatches before vehicles leave."),
            ("Proactive Contingencies:", "Automatically recommends alternate vehicles, bypass routes, and backup stoves when mission risk exceeds safety thresholds.")
        ],
        badge="COMPONENT 3: UNCERTAINTY",
        accent_color=ACCENT_GREEN
    )

    create_card(
        slide5, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2),
        "Mission Control Dashboard & Verification CLI",
        [
            ("Interactive Dashboard (ui/app.py):", "Built with Streamlit; provides global multi-order batch selection for hospitals, coastal schools, and hilltop camps simultaneously."),
            ("Live Visualizations:", "Renders 2D kitchen grids with interactive collision-free paths, road network maps, and dynamic CSP Gantt-style schedule tables."),
            ("Live Telemetry Toggles:", "Allows evaluators to toggle sensor spikes and flood hazards in real time, observing belief meters update dynamically."),
            ("Verification CLI (scripts/demo.py):", "Self-contained execution script verifying all search, CSP scheduling, infeasibility diagnosis, and Bayesian calculations with zero manual setup.")
        ],
        badge="INTERFACES",
        accent_color=ACCENT_CYAN
    )

    # -------------------------------------------------------------------------
    # SLIDE 6: Remaining Modules & Project Roadmap
    # -------------------------------------------------------------------------
    slide6 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide6)
    add_header(
        slide6,
        "Remaining Modules & Roadmap to Project Completion",
        category_tag="GROUP 16 | FUTURE PHASES"
    )

    create_card(
        slide6, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2),
        "Upcoming AI Modules",
        [
            ("Cooperative MARL (Multi-Agent RL):", "Train decentralized policies (QMIX / MAPPO / IQL) in a Gym kitchen environment for split-second reflexes and fluid handoffs under kitchen chaos."),
            ("Multi-Objective Reward Function:", "Reward = + R(Meals Delivered) - λ1 R(Delays) - λ2 R(Collisions) - λ3 R(Food Waste)."),
            ("MARL Baseline Comparisons:", "Empirically evaluate trained RL agents against rule-based baselines (Fixed Roles, Greedy Nearest-Task) on throughput and idle time."),
            ("Grounded Generative AI Layer:", "Implement specialized LLM personas (Coordinator, Chef, Dispatcher) grounded by calling our deterministic Search, CSP, and Bayesian tools.")
        ],
        badge="REMAINING MODULES",
        accent_color=ACCENT_CYAN
    )

    create_card(
        slide6, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2),
        "Benchmarking & Final Deliverables",
        [
            ("Explainable AI (XAI) Reports:", "LLM agent translates backend mathematical states into clear, natural language situation updates for human relief workers and hospital staff."),
            ("Ablation & Stress Testing:", "Quantify performance scaling from 2 to 30 concurrent disaster orders; measure system success rate with vs. without Bayesian risk adaptation."),
            ("Final Codebase Packaging:", "Ensure reproducible, one-click execution across any test environment with complete documentation and automated test suites."),
            ("Final Technical Report & Viva:", "Comprehensive documentation of mathematical models, algorithmic complexity, empirical graphs, and team member contributions.")
        ],
        badge="DELIVERABLES",
        accent_color=ACCENT_AMBER
    )

    # Save
    prs.save(str(OUTPUT_FILE))
    print(f"Presentation saved successfully to: {OUTPUT_FILE}")

if __name__ == "__main__":
    build_presentation()
