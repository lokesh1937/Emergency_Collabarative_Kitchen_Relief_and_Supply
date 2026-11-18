"""
Generate a professional PDF presentation guide and speaking script for Group 16.
Emergency Relief Kitchen & Relief-Supply System.
"""

import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

PDF_OUTPUT = Path(__file__).resolve().parent.parent / "Emergency_Kitchen_Relief_AI_Presentation_Guide.pdf"


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            super().showPage()
        super().save()

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Header (on pages after the first)
        if self._pageNumber > 1:
            self.drawString(40, 755, "Group 16 — Emergency Relief Kitchen AI — Presentation & Speaking Guide")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(40, 747, 572, 747)

        # Footer
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(572, 35, page_text)
        self.drawString(40, 35, "Confidential — Academic Presentation Defense & Viva Guide")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(40, 47, 572, 47)
        self.restoreState()


def create_presentation_pdf():
    doc = SimpleDocTemplate(
        str(PDF_OUTPUT),
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=50,
        bottomMargin=55
    )

    styles = getSampleStyleSheet()

    # Custom styles
    primary_color = colors.HexColor("#0F172A")    # Deep Navy
    accent_blue = colors.HexColor("#0284C7")      # Rich Cyan / Blue
    accent_green = colors.HexColor("#059669")     # Forest Green
    accent_amber = colors.HexColor("#D97706")     # Warm Amber
    text_dark = colors.HexColor("#1E293B")        # Slate Text
    bg_light = colors.HexColor("#F8FAFC")         # Off white

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=primary_color,
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12
    )

    slide_banner_style = ParagraphStyle(
        'SlideBanner',
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=colors.white
    )

    section_header_style = ParagraphStyle(
        'SectionHeader',
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=accent_blue,
        spaceBefore=8,
        spaceAfter=4
    )

    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=text_dark
    )

    script_style = ParagraphStyle(
        'ScriptStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#0F172A")
    )

    bold_script_prefix = ParagraphStyle(
        'ScriptPrefix',
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=accent_green
    )

    qa_q_style = ParagraphStyle(
        'QAQuestion',
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#991B1B")  # Deep Crimson
    )

    qa_a_style = ParagraphStyle(
        'QAAnswer',
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=text_dark
    )

    story = []

    # Title block
    story.append(Paragraph("Presentation Guide & Speaker Defense Script", title_style))
    story.append(Paragraph(
        "<b>Group 16</b> | <b>Collaborative Emergency Kitchen & Relief-Supply System</b><br/>"
        "Comprehensive slide-by-slide walkthrough, exact spoken scripts, technical emphasis, and viva defense answers.",
        subtitle_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=accent_blue, spaceAfter=14))

    # Helper function to generate slide section
    def add_slide_section(slide_num, slide_tag, slide_title, core_message, script_text, tech_points, viva_qa):
        # Banner Table
        banner_data = [[
            Paragraph(f"SLIDE {slide_num}: {slide_tag} — {slide_title.upper()}", slide_banner_style)
        ]]
        banner_table = Table(banner_data, colWidths=[532])
        banner_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), primary_color),
            ('PADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(banner_table)
        story.append(Spacer(1, 6))

        # Core message callout
        msg_data = [[
            Paragraph(f"<b>Core Takeaway:</b> {core_message}", body_style)
        ]]
        msg_table = Table(msg_data, colWidths=[532])
        msg_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), bg_light),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('LINELEFT', (0, 0), (0, -1), 3, accent_amber),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(msg_table)
        story.append(Spacer(1, 8))

        # Spoken Script Block
        story.append(Paragraph("WHAT TO SAY (SPOKEN SCRIPT):", section_header_style))
        script_data = [[
            Paragraph(f'"{script_text}"', script_style)
        ]]
        script_table = Table(script_data, colWidths=[532])
        script_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F0FDF4")),  # Soft green tint
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#BBF7D0")),
            ('LINELEFT', (0, 0), (0, -1), 3, accent_green),
            ('PADDING', (0, 0), (-1, -1), 7),
        ]))
        story.append(script_table)
        story.append(Spacer(1, 8))

        # Technical Key Points
        story.append(Paragraph("TECHNICAL CONCEPTS & HIGHLIGHTS TO EMPHASIZE:", section_header_style))
        tech_items = []
        for term, desc in tech_points:
            tech_items.append(Paragraph(f"• <b>{term}:</b> {desc}", body_style))
        
        tech_data = [[item] for item in tech_items]
        tech_table = Table(tech_data, colWidths=[532])
        tech_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ('PADDING', (0, 0), (-1, -1), 3),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ]))
        story.append(tech_table)
        story.append(Spacer(1, 8))

        # Viva Q&A
        story.append(Paragraph("ANTICIPATED VIVA / EVALUATOR QUESTIONS & WINNING DEFENSE:", section_header_style))
        qa_rows = []
        for q, a in viva_qa:
            qa_rows.append([
                Paragraph(f"<b>Q: {q}</b>", qa_q_style),
            ])
            qa_rows.append([
                Paragraph(f"<b>Defense:</b> {a}", qa_a_style),
            ])
        qa_table = Table(qa_rows, colWidths=[532])
        qa_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),  # Soft amber tint
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#FDE68A")),
            ('PADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(qa_table)
        story.append(Spacer(1, 14))

    # -------------------------------------------------------------------------
    # SLIDE 1: Problem Statement & Disaster Scenario
    # -------------------------------------------------------------------------
    add_slide_section(
        slide_num=1,
        slide_tag="PROBLEM STATEMENT & OVERVIEW",
        slide_title="The Disaster Relief Scenario",
        core_message="Frame the stakes immediately: disaster relief kitchens are not commercial cafes; they face physical corridor congestion, strict medical diets, and compounding road disruptions.",
        script_text=(
            "Good morning professors. We are Group 16, presenting the Collaborative Emergency Kitchen and Relief-Supply System. "
            "In major disasters like cyclones and flash floods, relief teams face a dual bottleneck. Inside temporary 7x7 field kitchens, "
            "chefs experience severe spatial congestion, shared equipment overloads, and narrow corridors. Outside, delivery vehicles must reach "
            "distant shelters over flood-vulnerable roads. Furthermore, demand is heterogeneous: trauma hospitals require strict low-glycemic diabetic rations, "
            "while evacuees need high-energy meals meeting UN World Food Programme standards. When stoves overheat and roads flood, simple uncoordinated efforts collapse. "
            "Our system automates and coordinates this entire pipeline."
        ),
        tech_points=[
            ("Heterogeneous Demand", "Diabetic vs. high-energy rations with distinct nutritional standards and preparation steps."),
            ("Physical Congestion", "7x7 grid with shared counters, sinks, and stoves where chefs bump into each other without planning."),
            ("Compounding Failures", "Simultaneous equipment thermal warnings, grain water leakage, and road causeway flooding.")
        ],
        viva_qa=[
            ("Why is this an AI problem rather than a standard logistics software problem?",
             "Standard software uses static queues. Here, agents move in shared 2D continuous time with physical collision constraints, tasks have multi-resource interval overlap constraints, and telemetry has noisy sensor false alarms requiring Bayesian probabilistic belief updates.")
        ]
    )

    story.append(PageBreak())

    # -------------------------------------------------------------------------
    # SLIDE 2: Core Objective & Computational Challenge
    # -------------------------------------------------------------------------
    add_slide_section(
        slide_num=2,
        slide_tag="PROBLEM STATEMENT & OVERVIEW",
        slide_title="Core Objective & Computational Challenge",
        core_message="Demonstrate that the system is not five disconnected homework scripts, but a synchronized, mathematically grounded AI pipeline.",
        script_text=(
            "Our objective is to engineer an autonomous multi-agent decision system that coordinates kitchen preparation, task scheduling, "
            "and road logistics under dynamic disruptions. As emphasized in the course guidelines, an emergency relief system cannot be solved "
            "as disconnected homework assignments. We integrate three core computational pillars into a unified architecture: Multi-Agent Search "
            "for physical collision avoidance, Constraint Satisfaction (CSP) for multi-resource scheduling, and Bayesian Reasoning for handling "
            "uncertain sensor alerts. Our measurable deliverables are zero collisions in narrow spaces, provably feasible chef schedules, automated "
            "diagnosis when orders are impossible, and proactive contingencies before disasters strike."
        ),
        tech_points=[
            ("Unified Pipeline", "Outputs of search, CSP, and Bayesian uncertainty directly constrain and feed one another."),
            ("Strict Infeasibility Audit", "Instead of returning null or crashing on impossible orders, the solver isolates exact mathematical bottlenecks."),
            ("Reproducibility Guideline", "Zero hardcoded local paths, self-contained open benchmarks, and fully deterministic verification.")
        ],
        viva_qa=[
            ("What are the measurable criteria for success in your project?",
             "1. Zero vertex collisions and zero edge-swap collisions in multi-agent pathfinding. 2. 100% adherence to workstation capacities and chef exclusivity. 3. Immediate root-cause diagnosis of over-constrained orders. 4. Proactive contingency activation when Bayesian delivery success probability falls below safe thresholds.")
        ]
    )

    story.append(PageBreak())

    # -------------------------------------------------------------------------
    # SLIDE 3: Why This Approach? (Heuristics & LLMs Fail)
    # -------------------------------------------------------------------------
    add_slide_section(
        slide_num=3,
        slide_tag="DESIGN JUSTIFICATION",
        slide_title="Why Naive Heuristics and Standalone LLMs Fail",
        core_message="Firmly justify why classical AI and Bayesian reasoning are essential; contrast with naive greedy rules and unconstrained LLMs.",
        script_text=(
            "A critical question is: Why can't we use simple greedy heuristics or an LLM like GPT-4 to run the kitchen? "
            "First, naive heuristics fail because assigning workers to the nearest free station creates corridor deadlocks and starves high-priority "
            "hospital meals of stove capacity. Static Gantt charts collapse as soon as a bridge floods. "
            "Second, standalone LLMs fail catastrophically: LLMs predict words, not physics. They have zero spatial memory in (x, y, t) space-time, "
            "hallucinating head-on collisions in tight corridors. In scheduling, LLMs double-book chefs and put 4 pots on a 2-pot stove because interval "
            "scheduling is an NP-hard combinatorial problem. Finally, LLMs cannot apply Bayes' Rule—they either panic or ignore noisy sensor alerts. "
            "Their multi-second API latency and risk of hallucinating allergenic ingredients make them dangerous for life-critical disaster relief."
        ),
        tech_points=[
            ("Spatial Blindness", "LLMs cannot simulate physical grid reservations or prevent edge-swap swaps."),
            ("Combinatorial Incompetence", "Interval overlap and multi-resource capacity checking require exact constraint propagation, not next-token prediction."),
            ("Probability Blindness", "Noisy sensors require formal posterior probability calculation via Bayes' Theorem, not qualitative guesswork.")
        ],
        viva_qa=[
            ("Where will LLMs actually be used in your final project?",
             "In our upcoming Phase 5, the LLM acts strictly as a communicator and high-level coordinator. It does NOT calculate paths or schedules; it queries our Search, CSP, and Bayesian modules as grounded tools and translates the results into natural language situation updates for human relief workers.")
        ]
    )

    story.append(PageBreak())

    # -------------------------------------------------------------------------
    # SLIDE 4: Architecture & Real-World Data Grounding
    # -------------------------------------------------------------------------
    add_slide_section(
        slide_num=4,
        slide_tag="ARCHITECTURE & DATASETS",
        slide_title="System Architecture & Real-World Data Grounding",
        core_message="Highlight that all data is grounded in official humanitarian standards (UN WFP, USDA, OSM) and explain the clear inter-module dataflow.",
        script_text=(
            "Our system avoids toy or arbitrary numbers. All domain files in our data/ directory are grounded in real benchmarks: "
            "nutrition targets follow UN World Food Programme 2,100 kcal standards and USDA FoodData Central allergen databases. "
            "Kitchen layouts are grounded in the Overcooked-AI research benchmark, and our road network uses real OpenStreetMap highway coordinates "
            "from coastal Odisha, capturing real distances and flood vulnerability. "
            "In our dataflow pipeline, incoming orders stream in. The Bayesian engine updates equipment reliability from noisy telemetry. "
            "Degraded stoves are flagged so the CSP solver avoids placing critical hospital meals on them. Road search calculates vehicle transit "
            "times, feeding hard delivery deadlines into the CSP solver. Finally, the CSP solver assigns chef timelines, which Time-Space A* translates "
            "into collision-free physical walking paths in sub-milliseconds."
        ),
        tech_points=[
            ("UN WFP & USDA Grounding", "2,100 kcal target, 10% protein, 17% fat, 73% carbs, with strict allergen and diabetic GI profiles."),
            ("Overcooked-AI Benchmark", "7x7 cramped tent and 10x8 field hospital layouts modeling physical contention corridors."),
            ("OSM Highway Graph", "Real GPS coordinates (lat/lon in coastal Odisha), road classifications, and flood vulnerability indices.")
        ],
        viva_qa=[
            ("Did you hardcode these road distances and recipes in Python files?",
             "No. In strict compliance with guidelines, all benchmarks reside in clean, validated JSON files (recipes.json, relief_network.json) loaded via Pydantic schemas. They execute entirely offline without requiring external API tokens or local paths.")
        ]
    )

    story.append(PageBreak())

    # -------------------------------------------------------------------------
    # SLIDE 5: Implemented Components (Search & CSP)
    # -------------------------------------------------------------------------
    add_slide_section(
        slide_num=5,
        slide_tag="CORE IMPLEMENTATION",
        slide_title="Multi-Agent Search & CSP Allocation",
        core_message="Detail how Time-Space A* mathematically prevents collisions and how CSP schedules resources while providing automated failure audits.",
        script_text=(
            "Now let us look at the code implementation. In pathfinding.py, our Time-Space A* algorithm searches across 3D coordinates (x, y, t). "
            "Using a prioritized reservation table, it mathematically guarantees zero vertex collisions—meaning two agents never occupy the same tile "
            "at time t—and zero edge collisions—meaning agents never swap adjacent tiles simultaneously. Lower-priority agents execute a wait action, "
            "yielding the corridor to chefs carrying hot food. For logistics, Dijkstra routing dynamically removes flooded bridges and reroutes vehicles in less than 1 millisecond. "
            "In csp_solver.py, orders are sorted by urgency weight and Earliest Deadline First. The solver enforces stove pot limits (maximum 2) and agent exclusivity. "
            "Crucially, we implemented an Automated Infeasibility Diagnosis: if an order has an impossible 2-minute deadline, it isolates the exact root cause "
            "explaining that preparation and transit exceed the deadline, rather than failing silently."
        ),
        tech_points=[
            ("Time-Space A* (x, y, t)", "Prioritized planning; reservation table checks (x, y, t) and edge transitions (u, v, t) -> (v, u, t+1)."),
            ("Earliest Deadline First (EDF)", "Hospital trauma orders (weight=10) preempt shelter orders; ties broken by earliest delivery deadline."),
            ("Automated Root-Cause Audit", "Differentiates between inventory stockouts, workstation capacity saturation, and temporal deadline violations.")
        ],
        viva_qa=[
            ("How does your search handle an agent blocking a corridor?",
             "The prioritized planner forces the lower-priority agent to either take an alternate route or execute a 'wait' in place at (x, y, t+1) until the higher-priority agent finishes traversing the bottleneck.")
        ]
    )

    story.append(PageBreak())

    # -------------------------------------------------------------------------
    # SLIDE 6: Implemented Components (Bayesian Uncertainty & UI)
    # -------------------------------------------------------------------------
    add_slide_section(
        slide_num=6,
        slide_tag="REASONING & USER INTERFACES",
        slide_title="Bayesian Uncertainty & Mission Control",
        core_message="Explain the exact Bayes' Rule calculation, joint delivery risk formula, and how the Streamlit dashboard makes testing interactive.",
        script_text=(
            "In bayesian_engine.py, we model uncertainty. Temperature sensors in temporary kitchens have false alarms. "
            "Given a prior operational belief of 0.94, when a thermal spike warning arrives, Bayes' Rule updates the posterior belief "
            "P(Healthy | Warning) down to 0.58. The stove is not dead, but degraded. The system also tracks warehouse moisture leaks to estimate usable grain. "
            "For every active order, it computes the joint success probability: P(Success) equals P(Equipment) times P(Inventory) times (1 minus Route Flood Risk). "
            "If P(Success) drops below safe thresholds, it prescribes proactive contingencies like reassigning to an elevated bypass road. "
            "To demonstrate this, our Streamlit dashboard (ui/app.py) provides full multi-order batch selection across hospitals and shelters, "
            "rendering live 2D kitchen movements, schedule tables, and telemetry toggles. Our CLI script (scripts/demo.py) verifies the entire math pipeline reproducibly."
        ),
        tech_points=[
            ("Bayes' Theorem Formula", "P(H|W) = [P(W|H) * P(H)] / [P(W|H)*P(H) + P(W|~H)*P(~H)] = (0.08*0.94) / (0.08*0.94 + 0.90*0.06) = 0.58."),
            ("Joint Risk Equation", "P(Success) = P(Equipment) * P(Inventory) * (1 - Route Flood Vulnerability)."),
            ("Streamlit Mission Control", "Interactive batch toggles, real-time risk gauge, and simulated flood disruptions.")
        ],
        viva_qa=[
            ("Why did P(Healthy) drop to 0.58 rather than 0.10?",
             "Because the false alarm rate is 8% while faulty stoves trigger warnings 90% of the time, and the prior reliability was very high (94%). Bayes' rule balances prior belief against noisy evidence mathematically.")
        ]
    )

    story.append(PageBreak())

    # -------------------------------------------------------------------------
    # SLIDE 7: Remaining Modules & Project Roadmap
    # -------------------------------------------------------------------------
    add_slide_section(
        slide_num=7,
        slide_tag="FUTURE PHASES",
        slide_title="Remaining Modules & Roadmap to Completion",
        core_message="Conclude with confidence by detailing the clear path forward: Multi-Agent RL, Grounded LLMs, and empirical benchmarking.",
        script_text=(
            "To bring the project to full completion, we have a clear technical roadmap for the upcoming phases. "
            "Next is Cooperative Multi-Agent Reinforcement Learning (MARL): we will train decentralized policies using algorithms like QMIX or MAPPO "
            "in a Gym-compatible kitchen environment. This gives chefs split-second instincts for fluid handoffs under kitchen chaos without re-running a full CSP solver. "
            "We will benchmark MARL against Fixed Roles and Greedy Nearest-Task baselines using a multi-objective reward function balancing throughput, delay, and food waste. "
            "Following that, we will integrate a Grounded Generative AI layer where LLM personas (Coordinator, Chef, Dispatcher) call our deterministic Search, CSP, "
            "and Bayesian tools to generate natural language situation updates for human relief workers. Finally, we will run scalability stress tests from 2 to 30 orders "
            "and compile our comprehensive technical report for the final viva defense. Thank you, and we welcome your questions."
        ),
        tech_points=[
            ("Cooperative MARL", "Decentralized execution with centralized training (QMIX/MAPPO) to learn emergent collaboration and handoffs."),
            ("Multi-Objective Reward", "R = +R(Meals) - λ1*R(Delays) - λ2*R(Collisions) - λ3*R(Waste)."),
            ("Grounded Tool Calling", "LLM acts as orchestrator, invoking underlying Python solvers via structured JSON schemas without hallucinating.")
        ],
        viva_qa=[
            ("Why do you need MARL if CSP already schedules tasks?",
             "CSP schedules macroscopic time slots (e.g. 10-minute blocks), but real kitchens experience microscopic delays—like dropping an onion or a pot boiling 10 seconds early. Rerunning CSP every second is computationally prohibitive; MARL provides decentralized, split-second reactive reflexes.")
        ]
    )

    # Build PDF
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Presentation Guide PDF generated successfully at: {PDF_OUTPUT}")


if __name__ == "__main__":
    create_presentation_pdf()
