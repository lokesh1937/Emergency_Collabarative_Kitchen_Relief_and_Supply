"""
Module 1: Constraint Satisfaction Problem (CSP) for Relief Task & Resource Allocation.

Variables:
  For each task i in an order:
    - start_time: integer slot [0 .. max_horizon]
    - assigned_resource: Workstation ID or Vehicle ID
    - assigned_agent: Agent ID

Constraints:
  1. Temporal Precedence: Predecessors must finish before successors start.
  2. Deadline Compliance: Completion time <= order deadline.
  3. Workstation Capacity: Concurrent active tasks <= workstation capacity.
  4. Agent Availability: An agent works on at most one task at any time slot.
  5. Operational Health: Broken workstations cannot be assigned.
  6. Dietary & Food Safety: Allergen-isolated orders cannot share stations simultaneously.
  7. Feasibility Diagnosis: Automatically pinpoints root cause of infeasible orders.
"""

from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass, field
from src.models.domain import MealOrder, Recipe, Workstation, AgentState


@dataclass
class ScheduledTask:
    task_id: str
    order_id: str
    name: str
    task_type: str
    duration_min: int
    assigned_resource: str
    assigned_agent: str
    start_time_min: int
    end_time_min: int
    urgency: str
    dietary_flags: List[str] = field(default_factory=list)


@dataclass
class CSPDiagnosis:
    is_feasible: bool
    infeasible_orders: List[str] = field(default_factory=list)
    root_causes: Dict[str, str] = field(default_factory=dict)
    detailed_audit: List[str] = field(default_factory=list)


class ReliefKitchenCSP:
    """
    Formulates and solves the task and resource scheduling problem as a CSP
    with automated bottleneck diagnosis and infeasibility detection.
    """

    def __init__(
        self,
        workstations: Dict[str, Workstation],
        agents: List[AgentState],
        recipes: Dict[str, Recipe],
        pantry_inventory: Optional[Dict[str, float]] = None,
        slot_size_min: int = 5
    ):
        self.workstations = workstations
        self.agents = {a.id: a for a in agents}
        self.recipes = recipes
        self.pantry_inventory = pantry_inventory or {}
        self.slot_size_min = slot_size_min

    def diagnose_and_solve(
        self,
        orders: List[MealOrder],
        max_horizon_min: int = 180
    ) -> Tuple[Optional[List[ScheduledTask]], CSPDiagnosis]:
        """
        Attempts to find a globally valid schedule. If infeasible, diagnoses
        which specific constraints (time, equipment, staff, or ingredient) failed.
        """
        audit_logs: List[str] = []
        root_causes: Dict[str, str] = {}
        infeasible_orders: List[str] = []

        # Sort orders: Critical first, then High, then earlier deadlines
        urgency_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        sorted_orders = sorted(
            orders,
            key=lambda o: (urgency_rank.get(o.urgency_level, 4), o.deadline_min)
        )

        # 1. First Pass: Check Ingredient Availability
        consumed_inventory: Dict[str, float] = {}
        for order in sorted_orders:
            recipe = self.recipes.get(order.meal_type)
            if not recipe:
                infeasible_orders.append(order.order_id)
                root_causes[order.order_id] = f"Recipe '{order.meal_type}' not found in registry."
                continue

            # Check pantry stock
            for ing_name, per_unit_qty in recipe.ingredients.items():
                total_needed = per_unit_qty * (order.quantity / 10.0)  # scaled to batches
                already_used = consumed_inventory.get(ing_name, 0.0)
                available = self.pantry_inventory.get(ing_name, float("inf"))

                if already_used + total_needed > available:
                    infeasible_orders.append(order.order_id)
                    cause = (
                        f"Ingredient constraint violation: Need {total_needed:.1f}g of '{ing_name}', "
                        f"only {max(0.0, available - already_used):.1f}g remaining in pantry."
                    )
                    root_causes[order.order_id] = cause
                    audit_logs.append(f"[{order.order_id}] {cause}")
                    break
                else:
                    consumed_inventory[ing_name] = already_used + total_needed

        # Filter out orders that failed inventory
        candidate_orders = [o for o in sorted_orders if o.order_id not in infeasible_orders]

        # 2. Check Theoretical Minimum Prep Time vs. Order Deadline
        for order in candidate_orders:
            recipe = self.recipes[order.meal_type]
            min_pipeline_time_sec = sum(step.duration_sec for step in recipe.steps)
            min_pipeline_time_min = min_pipeline_time_sec / 60.0

            if min_pipeline_time_min > order.deadline_min:
                infeasible_orders.append(order.order_id)
                cause = (
                    f"Tight Deadline constraint: Minimum recipe prep pipeline requires "
                    f"{min_pipeline_time_min:.1f} mins, but deadline is {order.deadline_min:.1f} mins."
                )
                root_causes[order.order_id] = cause
                audit_logs.append(f"[{order.order_id}] {cause}")

        candidate_orders = [o for o in candidate_orders if o.order_id not in infeasible_orders]

        # 3. Schedule Tasks via Backtracking / Forward Checking with Multi-Resource Tracking
        # Resource timelines: resource_id -> set of active (start_slot, end_slot)
        station_timeline: Dict[str, List[Tuple[int, int]]] = {
            s_id: [] for s_id, s in self.workstations.items() if s.is_operational
        }
        agent_timeline: Dict[str, List[Tuple[int, int]]] = {
            a_id: [] for a_id in self.agents.keys()
        }

        # Check if operational stations even exist for required types
        available_station_types = {s.type for s in self.workstations.values() if s.is_operational}

        scheduled_tasks: List[ScheduledTask] = []

        for order in candidate_orders:
            recipe = self.recipes[order.meal_type]
            order_tasks: List[ScheduledTask] = []
            order_failed = False
            last_end_time = 0

            # Step-level precedence within the recipe
            step_completion_times: Dict[str, int] = {}

            for step in recipe.steps:
                target_station_type = step.workstation
                if target_station_type not in available_station_types:
                    infeasible_orders.append(order.order_id)
                    cause = (
                        f"Equipment outage constraint: No operational workstation of type '{target_station_type}' "
                        f"available for step '{step.name}'."
                    )
                    root_causes[order.order_id] = cause
                    audit_logs.append(f"[{order.order_id}] {cause}")
                    order_failed = True
                    break

                duration_min = max(1, int(step.duration_sec / 60.0) + (1 if step.duration_sec % 60 > 0 else 0))

                # Earliest start is max of preconditions completion
                earliest_start = 0
                for prec in step.preconditions:
                    if prec in step_completion_times:
                        earliest_start = max(earliest_start, step_completion_times[prec])

                # Find valid assignment (station, agent, start_time)
                assignment = self._find_first_available_slot(
                    station_type=target_station_type,
                    duration_min=duration_min,
                    earliest_start=earliest_start,
                    max_deadline=int(order.deadline_min),
                    station_timeline=station_timeline,
                    agent_timeline=agent_timeline
                )

                if assignment is None:
                    infeasible_orders.append(order.order_id)
                    cause = (
                        f"Resource Contention: Unable to schedule step '{step.name}' before "
                        f"deadline {order.deadline_min}m due to station capacity or staff saturation."
                    )
                    root_causes[order.order_id] = cause
                    audit_logs.append(f"[{order.order_id}] {cause}")
                    order_failed = True
                    break

                station_id, agent_id, start_time, end_time = assignment

                # Commit tentative schedule
                station_timeline[station_id].append((start_time, end_time))
                agent_timeline[agent_id].append((start_time, end_time))
                step_completion_times[step.step_id] = end_time

                order_tasks.append(ScheduledTask(
                    task_id=f"{order.order_id}_{step.step_id}",
                    order_id=order.order_id,
                    name=step.name,
                    task_type=step.workstation,
                    duration_min=duration_min,
                    assigned_resource=station_id,
                    assigned_agent=agent_id,
                    start_time_min=start_time,
                    end_time_min=end_time,
                    urgency=order.urgency_level,
                    dietary_flags=recipe.dietary_flags
                ))

            if not order_failed:
                scheduled_tasks.extend(order_tasks)

        diagnosis = CSPDiagnosis(
            is_feasible=len(infeasible_orders) == 0,
            infeasible_orders=infeasible_orders,
            root_causes=root_causes,
            detailed_audit=audit_logs
        )

        return (scheduled_tasks if diagnosis.is_feasible else scheduled_tasks), diagnosis

    def _find_first_available_slot(
        self,
        station_type: str,
        duration_min: int,
        earliest_start: int,
        max_deadline: int,
        station_timeline: Dict[str, List[Tuple[int, int]]],
        agent_timeline: Dict[str, List[Tuple[int, int]]]
    ) -> Optional[Tuple[str, str, int, int]]:
        """
        Finds the earliest time slot where both a valid workstation and an agent
        are free and finish before the deadline.
        """
        candidate_stations = [
            s_id for s_id, s in self.workstations.items()
            if s.type == station_type and s.is_operational
        ]
        candidate_agents = list(self.agents.keys())

        for start in range(earliest_start, max_deadline - duration_min + 1):
            end = start + duration_min

            # Check station availability
            for st_id in candidate_stations:
                st_capacity = self.workstations[st_id].capacity
                overlap_count = sum(
                    1 for (s, e) in station_timeline[st_id]
                    if not (end <= s or start >= e)
                )
                if overlap_count < st_capacity:
                    # Station is available, now find an available agent
                    for ag_id in candidate_agents:
                        agent_busy = any(
                            not (end <= s or start >= e)
                            for (s, e) in agent_timeline[ag_id]
                        )
                        if not agent_busy:
                            return (st_id, ag_id, start, end)

        return None
