"""
Module 3: Reasoning Under Uncertainty using Bayesian Belief Updating.

Models:
1. Equipment Health: Updates belief in stove/oven reliability given sensor telemetry
   (e.g., voltage fluctuation, temperature anomalies).
2. Inventory Integrity: Distinguishes confirmed shortages, uncertain inventory
   estimates (spoilage/leakage), and predicted demand surges.
3. Transit Reliability: Road accessibility probabilities under adverse weather/floods.
4. Risk-Aware Decision Support: Estimates joint success probability for high-priority
   orders and triggers contingency protocols for vulnerable medical deliveries.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class OrderRiskAssessment:
    order_id: str
    destination: str
    urgency: str
    p_ingredients_sufficient: float
    p_equipment_reliable: float
    p_route_passable: float
    joint_success_probability: float
    risk_level: str  # low_risk, moderate_risk, high_risk_contingency_needed
    recommended_contingency: Optional[str] = None


class BayesianReliefReasoningEngine:
    """
    Probabilistic inference engine for disaster kitchen and relief operations.
    """

    def __init__(self):
        # Prior beliefs for equipment operational status
        # P(Operational = True) = 0.94
        self.equipment_prior_reliability: Dict[str, float] = {
            "S1": 0.94,
            "S2": 0.94,
            "C1": 0.99,
            "P1": 0.98,
            "K1": 0.99
        }

        # Likelihood parameters: P(Sensor Warning | Operational)
        # If Operational: False positive rate = 0.08
        # If Broken/Failing: True positive rate = 0.90
        self.p_warning_given_healthy = 0.08
        self.p_warning_given_faulty = 0.90

        # Current updated beliefs
        self.equipment_beliefs: Dict[str, float] = dict(self.equipment_prior_reliability)

        # Inventory belief distributions: ingredient -> {recorded_qty, p_uncontaminated}
        self.inventory_beliefs: Dict[str, Dict] = {}

    def update_equipment_belief(self, equipment_id: str, sensor_warning: bool) -> float:
        """
        Updates belief P(Equipment is Operational | Sensor Reading) via Bayes' Theorem:
        P(Healthy | Warning) = [P(Warning | Healthy) * P(Healthy)] / P(Warning)
        """
        p_healthy_prior = self.equipment_beliefs.get(equipment_id, 0.90)
        p_faulty_prior = 1.0 - p_healthy_prior

        if sensor_warning:
            p_evidence_healthy = self.p_warning_given_healthy
            p_evidence_faulty = self.p_warning_given_faulty
        else:
            p_evidence_healthy = 1.0 - self.p_warning_given_healthy
            p_evidence_faulty = 1.0 - self.p_warning_given_faulty

        # Marginal P(Evidence)
        p_evidence = (p_evidence_healthy * p_healthy_prior) + (p_evidence_faulty * p_faulty_prior)

        # Posterior via Bayes' Rule
        posterior_healthy = (p_evidence_healthy * p_healthy_prior) / max(p_evidence, 1e-9)
        self.equipment_beliefs[equipment_id] = round(posterior_healthy, 4)
        return self.equipment_beliefs[equipment_id]

    def register_inventory_observation(
        self,
        ingredient: str,
        recorded_quantity: float,
        storage_risk_event: Optional[str] = None
    ):
        """
        Updates inventory uncertainty state, distinguishing confirmed facts,
        uncertain estimates, and expected shrinkage.
        """
        p_usable = 0.98  # baseline high confidence
        if storage_risk_event == "water_leakage":
            p_usable = 0.45  # high risk of spoilage
        elif storage_risk_event == "high_humidity":
            p_usable = 0.80

        self.inventory_beliefs[ingredient] = {
            "recorded_qty": recorded_quantity,
            "p_usable": p_usable,
            "expected_usable_qty": round(recorded_quantity * p_usable, 2),
            "status": "confirmed_shortage" if recorded_quantity == 0 else (
                "uncertain_estimate" if p_usable < 0.90 else "reliable_stock"
            )
        }

    def assess_order_risk(
        self,
        order_id: str,
        meal_type: str,
        quantity: int,
        destination: str,
        urgency: str,
        route_flood_vulnerability: float,
        assigned_stove_id: str = "S1"
    ) -> OrderRiskAssessment:
        """
        Computes joint success probability P(Success) across all uncertain factors:
        P(Success) = P(Inventory) * P(Equipment) * P(Route)
        """
        # 1. Equipment reliability belief
        p_equip = self.equipment_beliefs.get(assigned_stove_id, 0.90)

        # 2. Inventory confidence: average confidence of ingredients
        # In a disaster, default to 0.92 unless specific warnings noted
        p_inv = 0.92
        if "rice" in meal_type.lower() and "polished_rice_g" in self.inventory_beliefs:
            p_inv = self.inventory_beliefs["polished_rice_g"]["p_usable"]

        # 3. Route accessibility under weather/flood
        # P(Passable) = 1.0 - (flood_vulnerability * current_rainfall_index)
        rainfall_severity = 0.60  # e.g. moderate-heavy cyclone rain
        p_route = round(max(0.05, 1.0 - (route_flood_vulnerability * rainfall_severity)), 3)

        joint_prob = round(p_equip * p_inv * p_route, 4)

        if joint_prob >= 0.75:
            risk_level = "low_risk"
            contingency = None
        elif joint_prob >= 0.50:
            risk_level = "moderate_risk"
            contingency = "Prepare secondary route or pre-stage backup burner."
        else:
            risk_level = "high_risk_contingency_needed"
            contingency = (
                "CRITICAL: Reassign to elevated bypass route, allocate backup Stove S2, "
                "and verify dry-pantry stock immediately."
            )

        return OrderRiskAssessment(
            order_id=order_id,
            destination=destination,
            urgency=urgency,
            p_ingredients_sufficient=p_inv,
            p_equipment_reliable=p_equip,
            p_route_passable=p_route,
            joint_success_probability=joint_prob,
            risk_level=risk_level,
            recommended_contingency=contingency
        )
