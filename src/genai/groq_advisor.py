"""
Module 5 — Grounded Generative AI Incident Commander
Group 16: Collaborative Emergency Kitchen & Relief Supply System

Uses Groq (free tier, llama-3.1-8b-instant) to generate natural-language
XAI (Explainable AI) briefings that translate the mathematical outputs of
Modules 1-4 (Search/MAPF, CSP, Bayesian, MARL) into clear, actionable
mission commander advisories for field hospital staff and shelter liaisons.

The system is GROUNDED — the LLM never invents numbers; it only explains
deterministic outputs that our AI modules have already computed.

If GROQ_API_KEY is missing or the API call fails, falls back to a rich
deterministic template generator so the project always keeps working.
"""

import os
import json
import textwrap
from typing import Optional
from pathlib import Path

# ── Load .env automatically ──────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass  # dotenv optional; env vars may be set externally

# ── Groq client (lazy, so import never fails without the key) ─────────────────
_groq_client = None
_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")


def _get_groq_client():
    global _groq_client
    if _groq_client is not None:
        return _groq_client
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key or api_key == "your_groq_api_key_here":
        return None
    try:
        from groq import Groq
        _groq_client = Groq(api_key=api_key, timeout=8.0, max_retries=1)
        return _groq_client
    except Exception:
        return None


# ── Deterministic fallback generator ─────────────────────────────────────────

def _deterministic_brief(context: dict) -> dict:
    """
    Builds a structured XAI incident briefing from raw algorithmic outputs
    without calling any external API. Used as fallback or when no key is set.
    """
    meals = context.get("meals_delivered", 0)
    total = context.get("target_meals", 2)
    collisions = context.get("total_collisions", 0)
    joint_p = context.get("joint_success_prob", 0.828)
    stove_p = context.get("stove_healthy_prob", 0.94)
    policy = context.get("policy_type", "marl")
    route = context.get("route_summary", "KITCHEN → BRIDGE_1 → HOSPITAL_DISTRICT")
    flood_active = context.get("flood_active", False)
    thermal_alert = context.get("thermal_alert", False)
    csp_feasible = context.get("csp_feasible", True)
    csp_root_causes = context.get("csp_root_causes", [])

    # ── Situation assessment ──
    completion_rate = meals / max(total, 1)
    if completion_rate >= 1.0:
        ops_status = "MISSION COMPLETE"
        ops_color = "green"
    elif completion_rate >= 0.5:
        ops_status = "OPERATIONS NOMINAL"
        ops_color = "amber"
    else:
        ops_status = "BEHIND SCHEDULE"
        ops_color = "red"

    # ── Build XAI sections ──
    policy_map = {
        "marl": "Cooperative MARL (Value Decomposition Network)",
        "fixed_roles": "Fixed Role Allocation (Rule-Based Baseline)",
        "greedy_nearest": "Greedy Nearest-Task Heuristic (Baseline)",
    }
    policy_label = policy_map.get(policy, policy)

    sections = []

    # 1. Situation report
    sections.append({
        "heading": "🚨 SITUATION REPORT",
        "text": (
            f"Meals delivered: {meals}/{total} ({int(completion_rate*100)}% completion). "
            f"Agent coordination policy active: {policy_label}. "
            f"Inter-agent collisions recorded this episode: {collisions}. "
            + ("All routes operating normally. " if not flood_active else
               "⚠️ FLASH FLOOD detected on Bridge E1 — routing via inland bypass. ")
            + ("Stove S1 nominal. " if not thermal_alert else
               f"⚠️ Thermal sensor spike on Stove S1 — Bayesian belief P(S1 Healthy) = {stove_p*100:.1f}% (degraded). ")
        )
    })

    # 2. MARL/Search explanation
    policy_why = {
        "marl": (
            "The VDN cooperative policy trained agents to share a decomposed team reward, "
            "enabling implicit role assignment without explicit communication. "
            "Agent 1 (blue-hat) anchors at the stove; Agent 2 (green-hat) cycles pantry→cutting board→handoff; "
            "Agent 3 (red-hat) manages last-mile delivery pickup. "
            f"Corridor yielding at column 3 reduced deadlock probability vs. greedy baseline."
        ),
        "fixed_roles": (
            "Fixed Role Allocation assigns static responsibilities: Agent 0 handles Pantry→Stove, "
            "Agent 1 handles Cutting→Stove, Agent 2 handles Dispatch. "
            "This baseline guarantees no communication overhead but cannot adapt to workstation blockages."
        ),
        "greedy_nearest": (
            "The Greedy Nearest-Task heuristic assigns each agent the closest uncompleted task at every step. "
            "BFS shortest-path navigation avoids countertop obstacles, but this policy "
            "may cause vertex collisions in the central corridor under simultaneous demand."
        ),
    }
    sections.append({
        "heading": "🤖 WHY AGENTS MADE THESE DECISIONS",
        "text": policy_why.get(policy, f"Policy '{policy}' active.")
    })

    # 3. Bayesian risk explanation
    if thermal_alert:
        bayes_text = (
            f"Bayesian belief update triggered by thermal sensor spike. "
            f"Prior P(S1 Healthy) = 0.94 updated via Bayes' Rule: "
            f"P(S1 Healthy | Warning) = {stove_p:.4f}. "
            "Contingency: Pre-stage Stove S2 as backup, reduce concurrent cooking load on S1."
        )
    else:
        bayes_text = (
            f"No anomalies on monitored equipment. P(Stove S1 Operational) = {stove_p*100:.1f}%. "
            "Joint mission success probability remains healthy."
        )
    sections.append({
        "heading": "🎲 BAYESIAN RISK ASSESSMENT",
        "text": bayes_text
    })

    # 4. CSP schedule explanation
    if not csp_feasible:
        csp_text = (
            "⚠️ CSP solver detected INFEASIBILITY in the current order batch. "
            f"Root causes identified: {', '.join(csp_root_causes) if csp_root_causes else 'tight deadlines / capacity saturation'}. "
            "Recommended action: defer lowest-urgency order or request additional workstation capacity."
        )
    else:
        csp_text = (
            "CSP task allocator successfully scheduled all active orders within capacity constraints. "
            "Inter-workstation assignments are interleaved to prevent bottleneck at the stove station. "
            "All meal deadlines satisfiable within the current 60-minute planning horizon."
        )
    sections.append({
        "heading": "📋 CSP SCHEDULE EXPLANATION",
        "text": csp_text
    })

    # 5. Joint mission advisory
    risk_label = "LOW RISK" if joint_p >= 0.80 else ("MODERATE RISK" if joint_p >= 0.60 else "HIGH RISK")
    sections.append({
        "heading": "✅ MISSION ADVISORY",
        "text": (
            f"Joint mission success P(Success) = {joint_p*100:.1f}% — {risk_label}. "
            f"Delivery route: {route}. "
            + ("No contingency action required. Continue standard operations." if joint_p >= 0.75 else
               "CONTINGENCY RECOMMENDED: Notify receiving facility of potential delay; "
               "activate secondary vehicle standby if P(Success) drops below 60%.")
        )
    })

    return {
        "source": "deterministic_fallback",
        "model": "rule-based XAI template",
        "ops_status": ops_status,
        "ops_color": ops_color,
        "sections": sections,
        "joint_success_prob": joint_p,
        "meals_delivered": meals,
        "target_meals": total,
    }


# ── Groq-powered brief ────────────────────────────────────────────────────────

def generate_xai_brief(context: dict) -> dict:
    """
    Generates a grounded XAI incident commander briefing.

    context keys:
        meals_delivered       int
        target_meals          int
        total_collisions      int
        joint_success_prob    float (0–1)
        stove_healthy_prob    float (0–1)
        policy_type           str  ('marl' | 'fixed_roles' | 'greedy_nearest')
        route_summary         str
        flood_active          bool
        thermal_alert         bool
        csp_feasible          bool
        csp_root_causes       list[str]
        csp_tasks_count       int

    Returns:
        dict with 'source', 'model', 'ops_status', 'sections' list
    """
    client = _get_groq_client()
    if client is None:
        return _deterministic_brief(context)

    # Build a tightly scoped system prompt
    system_prompt = textwrap.dedent("""
        You are the AI Incident Commander for a collaborative emergency relief kitchen.
        You receive precise mathematical outputs from four AI modules and must translate them
        into a clear, structured situation briefing for hospital doctors and field relief coordinators.

        Rules:
        - NEVER invent numbers. Use ONLY the values provided in the user message.
        - Be concise and direct — relief workers need fast, actionable information.
        - Explain WHY each module made its decision in plain English.
        - Format your response as exactly 5 sections, each beginning with its emoji heading on its own line.
        - Total response: 220–300 words.

        Section headings (use exactly these):
        🚨 SITUATION REPORT
        🤖 WHY AGENTS MADE THESE DECISIONS
        🎲 BAYESIAN RISK ASSESSMENT
        📋 CSP SCHEDULE EXPLANATION
        ✅ MISSION ADVISORY
    """).strip()

    # Compact, grounded user message
    meals = context.get("meals_delivered", 0)
    total = context.get("target_meals", 2)
    collisions = context.get("total_collisions", 0)
    joint_p = context.get("joint_success_prob", 0.828)
    stove_p = context.get("stove_healthy_prob", 0.94)
    policy = context.get("policy_type", "marl")
    route = context.get("route_summary", "KITCHEN → HOSPITAL_DISTRICT")
    flood_active = context.get("flood_active", False)
    thermal_alert = context.get("thermal_alert", False)
    csp_feasible = context.get("csp_feasible", True)
    csp_root_causes = context.get("csp_root_causes", [])
    csp_count = context.get("csp_tasks_count", 0)

    policy_map = {
        "marl": "Cooperative MARL (VDN - Value Decomposition Network)",
        "fixed_roles": "Fixed Role Allocation Baseline",
        "greedy_nearest": "Greedy Nearest-Task Heuristic Baseline",
    }

    user_message = textwrap.dedent(f"""
        ALGORITHMIC OUTPUTS — DO NOT ALTER THESE NUMBERS:

        MARL/Search Module:
        - Policy: {policy_map.get(policy, policy)}
        - Meals delivered: {meals} / {total}
        - Total inter-agent collisions: {collisions}

        Bayesian Module:
        - P(Stove S1 Healthy) = {stove_p:.4f}
        - Thermal sensor alert active: {thermal_alert}
        - Flash flood on Bridge E1: {flood_active}
        - Joint mission P(Success) = {joint_p:.4f}

        CSP Module:
        - Feasible schedule found: {csp_feasible}
        - Root causes of infeasibility (if any): {csp_root_causes if not csp_feasible else 'N/A'}
        - Number of tasks scheduled: {csp_count}

        Logistics Module:
        - Active delivery route: {route}

        Now write the 5-section incident briefing.
    """).strip()

    try:
        response = client.chat.completions.create(
            model=_GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.4,
            max_tokens=512,
        )
        raw_text = response.choices[0].message.content.strip()

        # Parse sections out of the LLM response
        headings = [
            "🚨 SITUATION REPORT",
            "🤖 WHY AGENTS MADE THESE DECISIONS",
            "🎲 BAYESIAN RISK ASSESSMENT",
            "📋 CSP SCHEDULE EXPLANATION",
            "✅ MISSION ADVISORY",
        ]
        sections = []
        for i, h in enumerate(headings):
            start = raw_text.find(h)
            if start == -1:
                continue
            end = len(raw_text)
            for j in range(i + 1, len(headings)):
                nxt = raw_text.find(headings[j])
                if nxt != -1:
                    end = nxt
                    break
            body = raw_text[start + len(h):end].strip()
            sections.append({"heading": h, "text": body})

        # If parsing failed, return the whole text as one section
        if not sections:
            sections = [{"heading": "📡 INCIDENT COMMANDER BRIEF", "text": raw_text}]

        # Determine ops status from meal completion
        completion = meals / max(total, 1)
        ops_status = "MISSION COMPLETE" if completion >= 1.0 else ("NOMINAL" if completion >= 0.5 else "BEHIND SCHEDULE")
        ops_color = "green" if completion >= 1.0 else ("amber" if completion >= 0.5 else "red")

        return {
            "source": "groq_llm",
            "model": _GROQ_MODEL,
            "ops_status": ops_status,
            "ops_color": ops_color,
            "sections": sections,
            "joint_success_prob": joint_p,
            "meals_delivered": meals,
            "target_meals": total,
            "tokens_used": response.usage.total_tokens if response.usage else None,
        }

    except Exception as e:
        # Any Groq error → fall back to deterministic
        fallback = _deterministic_brief(context)
        fallback["groq_error"] = str(e)
        return fallback
