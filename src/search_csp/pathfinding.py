"""
Module 1: Search & Pathfinding.
Implements:
1. Multi-Agent Path Finding (MAPF) in the kitchen grid using Time-Space A*
   with Prioritized Planning (avoiding vertex and edge/swap collisions).
2. Road network routing for relief vehicles with dynamic flood/roadblock avoidance.
"""

from typing import List, Tuple, Dict, Set, Optional
import heapq
from src.models.kitchen import KitchenGrid
from src.models.logistics import LogisticsNetwork


class TimeSpaceAStar:
    """
    Time-Space A* pathfinder for single-agent path planning against a reservation table
    of dynamic obstacles and other agents' reserved space-time paths.
    """

    def __init__(self, grid: KitchenGrid):
        self.grid = grid

    def heuristic(self, current: Tuple[int, int], goal: Tuple[int, int]) -> int:
        """Manhattan distance heuristic."""
        return abs(current[0] - goal[0]) + abs(current[1] - goal[1])

    def find_path(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        reservation_table: Set[Tuple[int, int, int]],  # (r, c, t)
        edge_reservation_table: Set[Tuple[int, int, int, int, int]],  # (r1, c1, r2, c2, t)
        max_time: int = 100
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Finds a collision-free path from start to goal starting at t=0.
        Avoids:
        - Vertex collision: (r, c, t) in reservation_table
        - Edge swap collision: (prev_r, prev_c, next_r, next_c, t) in edge_reservation_table
        """
        # Priority queue stores (f_score, g_score, (r, c), t, path)
        open_set = []
        h_start = self.heuristic(start, goal)
        heapq.heappush(open_set, (h_start, 0, start, 0, [start]))

        # Visited states: (r, c, t) -> g_score
        visited: Dict[Tuple[int, int, int], int] = {}

        while open_set:
            f, g, (r, c), t, path = heapq.heappop(open_set)

            if (r, c) == goal:
                return path

            if t >= max_time:
                continue

            state_key = (r, c, t)
            if state_key in visited and visited[state_key] <= g:
                continue
            visited[state_key] = g

            next_t = t + 1

            # Candidate moves: 4-directional moves + Wait-in-place
            moves = self.grid.get_valid_neighbors(r, c) + [(r, c)]

            for nr, nc in moves:
                # 1. Check Vertex Collision: Is (nr, nc) occupied at next_t?
                if (nr, nc, next_t) in reservation_table:
                    continue

                # 2. Check Edge Collision: Are two agents swapping tiles?
                if (nr, nc, r, c, t) in edge_reservation_table:
                    continue

                next_g = g + 1
                next_h = self.heuristic((nr, nc), goal)
                next_f = next_g + next_h

                if (nr, nc, next_t) not in visited or visited[(nr, nc, next_t)] > next_g:
                    heapq.heappush(open_set, (next_f, next_g, (nr, nc), next_t, path + [(nr, nc)]))

        return None


class MultiAgentKitchenPlanner:
    """
    Coordinates collision-free trajectories for multiple kitchen agents using Prioritized Planning.
    Higher priority agents reserve space-time paths first.
    """

    def __init__(self, grid: KitchenGrid):
        self.grid = grid
        self.pathfinder = TimeSpaceAStar(grid)

    def plan_paths_for_agents(
        self,
        agent_missions: List[Dict]
        # [{'agent_id': 'chef_1', 'start': (1,3), 'goal': (1,4), 'priority': 10}, ...]
    ) -> Dict[str, List[Tuple[int, int]]]:
        """
        Plans joint collision-free paths for all agents ordered by priority.
        """
        # Sort missions descending by priority
        sorted_missions = sorted(agent_missions, key=lambda m: m.get("priority", 0), reverse=True)

        reservation_table: Set[Tuple[int, int, int]] = set()
        edge_reservation_table: Set[Tuple[int, int, int, int, int]] = set()
        planned_paths: Dict[str, List[Tuple[int, int]]] = {}

        for mission in sorted_missions:
            agent_id = mission["agent_id"]
            start = mission["start"]
            goal = mission["goal"]

            path = self.pathfinder.find_path(
                start=start,
                goal=goal,
                reservation_table=reservation_table,
                edge_reservation_table=edge_reservation_table
            )

            if path is None:
                # If direct path fails, try waiting at start for a few timesteps
                planned_paths[agent_id] = [start]  # fallback stationary
                continue

            planned_paths[agent_id] = path

            # Reserve the planned space-time coordinates
            for t, coord in enumerate(path):
                reservation_table.add((coord[0], coord[1], t))
                if t > 0:
                    prev_coord = path[t - 1]
                    # Reserve directed movement: from prev_coord at t-1 to coord at t
                    edge_reservation_table.add((prev_coord[0], prev_coord[1], coord[0], coord[1], t - 1))

            # Keep goal reserved for remaining time horizon so others don't collide at goal
            goal_r, goal_c = path[-1]
            for pad_t in range(len(path), len(path) + 15):
                reservation_table.add((goal_r, goal_c, pad_t))

        return planned_paths

    def plan_cooperative_step(self, env) -> Tuple[Dict[str, int], Dict[str, str]]:
        """
        Computes one collision-free joint action step for all agents in MultiAgentKitchenEnv
        using Time-Space A* receding-horizon planning with corridor yielding.
        """
        from src.rl.kitchen_env import Action, Item

        sink_coord = (5, 1)
        cutting_coord = (3, 1)
        stove_coord = (1, 5)

        pantry_acc = (1, 2)
        sink_acc = (5, 2)
        cutting_acc = (3, 2)
        stove_acc = (1, 4)
        packaging_acc = (3, 4)
        delivery_acc = (5, 4)

        sink_st = env.workstations[sink_coord]
        cut_st = env.workstations[cutting_coord]
        stove_st = env.workstations[stove_coord]

        goals: Dict[str, Tuple[Tuple[int, int], int, bool, str]] = {}

        # Chef 1 (Prep specialist: Pantry -> Sink -> Cutting)
        c1_id = env.agent_ids[0]
        c1_held = env.agent_states[c1_id]["held"]
        if c1_held == Item.RAW_VEG:
            if sink_st["contents"] == Item.NONE:
                goals[c1_id] = (sink_acc, 10, True, "To Sink (Wash)")
            else:
                goals[c1_id] = (sink_acc, 8, False, "Wait Sink")
        elif c1_held == Item.WASHED_VEG:
            if cut_st["contents"] == Item.NONE:
                goals[c1_id] = (cutting_acc, 11, True, "To Cutting Board")
            else:
                goals[c1_id] = (cutting_acc, 8, False, "Wait Cutting")
        elif c1_held == Item.CHOPPED_VEG:
            if stove_st["contents"] == Item.NONE:
                goals[c1_id] = (stove_acc, 12, True, "To Stove")
            else:
                goals[c1_id] = (packaging_acc, 5, False, "Yield Alcove")
        else:
            if sink_st["contents"] == Item.WASHED_VEG:
                goals[c1_id] = (sink_acc, 10, True, "Pickup Washed Veg")
            elif sink_st["contents"] == Item.RAW_VEG:
                goals[c1_id] = (sink_acc, 7, False, "Washing at Sink")
            elif env.meals_delivered + (1 if stove_st["contents"] != Item.NONE else 0) + (1 if cut_st["contents"] != Item.NONE else 0) < env.target_meals:
                goals[c1_id] = (pantry_acc, 9, True, "Fetch Pantry Rations")
            else:
                goals[c1_id] = (pantry_acc, 3, False, "Standby Pantry")

        # Chef 2 (Cook lead: Cutting -> Stove, yields in alcove (3,4))
        c2_id = env.agent_ids[1]
        c2_held = env.agent_states[c2_id]["held"]
        if c2_held == Item.CHOPPED_VEG:
            if stove_st["contents"] == Item.NONE:
                goals[c2_id] = (stove_acc, 13, True, "Load Stove Pot")
            else:
                goals[c2_id] = (packaging_acc, 6, False, "Hold Until Pot Free")
        elif c2_held == Item.COOKED_STEW:
            goals[c2_id] = (delivery_acc, 14, True, "Deliver Hot Stew")
        else:
            if cut_st["contents"] == Item.CHOPPED_VEG and stove_st["contents"] == Item.NONE:
                goals[c2_id] = (cutting_acc, 12, True, "Pickup Chopped Veg")
            else:
                goals[c2_id] = (packaging_acc, 4, False, "Yield Alcove (3,4)")

        # Logistics Runner (Dispatch: Stove -> Delivery, yields at (5,4))
        r_id = env.agent_ids[2]
        r_held = env.agent_states[r_id]["held"]
        if r_held == Item.COOKED_STEW:
            goals[r_id] = (delivery_acc, 15, True, "Dispatch Meal")
        else:
            if stove_st["contents"] == Item.COOKED_STEW:
                goals[r_id] = (stove_acc, 14, True, "Collect Ready Stew")
            else:
                goals[r_id] = (delivery_acc, 2, False, "Standby Dispatch")

        alcoves = {pantry_acc, sink_acc, cutting_acc, stove_acc, packaging_acc, delivery_acc}
        spine = {(1, 3), (2, 3), (3, 3), (4, 3), (5, 3)}
        cur_positions = {aid: tuple(env.agent_states[aid]["pos"]) for aid in env.agent_ids}

        def effective_priority(aid: str) -> Tuple[int, int, int]:
            cur_p = cur_positions[aid]
            tgt_p, prio, _, _ = goals[aid]
            goal_occupied_by_other = any(
                cur_positions[o] == tgt_p for o in env.agent_ids if o != aid
            )
            in_spine = 1 if (cur_p in spine and tgt_p != cur_p and not goal_occupied_by_other) else 0
            can_advance = 1 if not goal_occupied_by_other else 0
            return (in_spine, can_advance, prio)

        ordered_agents = sorted(env.agent_ids, key=effective_priority, reverse=True)
        res_table: Set[Tuple[int, int, int]] = set()
        edge_res_table: Set[Tuple[int, int, int, int, int]] = set()
        actions: Dict[str, int] = {}
        action_notes: Dict[str, str] = {}

        for a_id in ordered_agents:
            cur_pos = cur_positions[a_id]
            target_tile, _, should_interact, label = goals[a_id]

            if cur_pos == target_tile and should_interact:
                actions[a_id] = Action.INTERACT
                action_notes[a_id] = label
                for pt_t in range(4):
                    res_table.add((cur_pos[0], cur_pos[1], pt_t))
                continue

            local_res = set(res_table)
            for other_id, other_pos in cur_positions.items():
                if other_id != a_id and other_id not in actions and other_pos in alcoves:
                    local_res.add((other_pos[0], other_pos[1], 1))

            path = self.pathfinder.find_path(
                start=cur_pos,
                goal=target_tile,
                reservation_table=local_res,
                edge_reservation_table=edge_res_table,
                max_time=25
            )

            if path is None or (len(path) == 1 and cur_pos in spine):
                for alcove in [packaging_acc, delivery_acc, stove_acc, pantry_acc, sink_acc, cutting_acc]:
                    occupied_or_reserved = (
                        (alcove[0], alcove[1], 1) in res_table
                        or any(cur_positions[o] == alcove for o in env.agent_ids if o != a_id)
                    )
                    if not occupied_or_reserved:
                        alt = self.pathfinder.find_path(
                            start=cur_pos,
                            goal=alcove,
                            reservation_table=local_res,
                            edge_reservation_table=edge_res_table,
                            max_time=12
                        )
                        if alt and len(alt) > 1:
                            path = alt
                            label = "Yield Corridor"
                            break

            if path and len(path) >= 2:
                next_pos = path[1]
                blocked_by_stationary = any(
                    cur_positions[o] == next_pos and (o not in actions or actions[o] in (Action.STAY, Action.INTERACT))
                    for o in env.agent_ids if o != a_id
                )
                if blocked_by_stationary:
                    actions[a_id] = Action.STAY
                    action_notes[a_id] = f"Yield ({label})"
                    for pt_t in range(3):
                        res_table.add((cur_pos[0], cur_pos[1], pt_t))
                else:
                    dr, dc = next_pos[0] - cur_pos[0], next_pos[1] - cur_pos[1]
                    act = Action.STAY
                    for k, delta in Action.DELTAS.items():
                        if k != Action.INTERACT and delta == (dr, dc):
                            act = k
                            break
                    actions[a_id] = act
                    action_notes[a_id] = label if act != Action.STAY else f"Yield ({label})"
                    for pt_t, coord in enumerate(path[:8]):
                        res_table.add((coord[0], coord[1], pt_t))
                        if pt_t > 0:
                            prev_c = path[pt_t - 1]
                            edge_res_table.add((prev_c[0], prev_c[1], coord[0], coord[1], pt_t - 1))
            else:
                actions[a_id] = Action.STAY
                action_notes[a_id] = label if cur_pos == target_tile else "Yield/Wait"
                for pt_t in range(3):
                    res_table.add((cur_pos[0], cur_pos[1], pt_t))

        changed = True
        while changed:
            changed = False
            resolved_next = {}
            for a_id in env.agent_ids:
                cur_p = cur_positions[a_id]
                dr, dc = Action.DELTAS[actions[a_id]]
                resolved_next[a_id] = (cur_p[0] + dr, cur_p[1] + dc)

            for i, a_id in enumerate(ordered_agents):
                for b_id in ordered_agents[i + 1:]:
                    if resolved_next[a_id] == resolved_next[b_id] or (
                        resolved_next[a_id] == cur_positions[b_id]
                        and resolved_next[b_id] == cur_positions[a_id]
                    ):
                        actions[b_id] = Action.STAY
                        action_notes[b_id] = "Yield Safety"
                        changed = True
                        break
                if changed:
                    break

        return actions, action_notes

    def simulate_kitchen_workflow(self, target_meals: int = 2, max_steps: int = 80) -> Dict:
        """
        Simulates a full multi-stage kitchen episode using Time-Space A* receding-horizon
        planning with dynamic yielding in alcoves, driving MultiAgentKitchenEnv from raw
        ingredients through washing, chopping, simmering, and final delivery.
        """
        from src.rl.kitchen_env import MultiAgentKitchenEnv, Item

        env = MultiAgentKitchenEnv(
            layout_name="cramped_relief_tent",
            max_steps=max_steps,
            target_meals=target_meals
        )
        env.reset()

        item_names = {
            Item.NONE: "empty",
            Item.RAW_VEG: "raw_veg",
            Item.WASHED_VEG: "washed_veg",
            Item.CHOPPED_VEG: "chopped_veg",
            Item.COOKED_STEW: "cooked_stew",
            Item.PACKED_MEAL: "packed_meal",
        }

        frames = []

        def snapshot(t_idx: int, action_notes: Dict[str, str], step_coll: int, total_coll: int, meals: int):
            agents_dict = {}
            for a_id in env.agent_ids:
                st = env.agent_states[a_id]
                agents_dict[a_id] = {
                    "pos": list(st["pos"]),
                    "facing": list(st["facing"]),
                    "held": item_names.get(st["held"], "empty"),
                    "action": action_notes.get(a_id, "READY")
                }
            stations_dict = {}
            for coord, w in env.workstations.items():
                if w["contents"] != Item.NONE:
                    stations_dict[f"{coord[0]}_{coord[1]}"] = {
                        "id": w["id"],
                        "type": w["type"],
                        "contents": item_names.get(w["contents"], "busy"),
                        "timer": w["timer"]
                    }
            frames.append({
                "t": t_idx,
                "agents": agents_dict,
                "stations": stations_dict,
                "meals_delivered": meals,
                "target_meals": target_meals,
                "collisions": step_coll,
                "total_collisions": total_coll
            })

        snapshot(0, {a: "READY" for a in env.agent_ids}, 0, 0, 0)

        for step_idx in range(1, max_steps + 1):
            actions, action_notes = self.plan_cooperative_step(env)
            _, _, done, info = env.step(actions)
            snapshot(
                step_idx,
                action_notes,
                info["step_collisions"],
                info["total_collisions"],
                info["meals_delivered"]
            )
            if done:
                break

        return {
            "success": True,
            "frames": frames,
            "total_steps": len(frames),
            "meals_delivered": env.meals_delivered,
            "total_collisions": env.total_collisions
        }


class ReliefLogisticsRouter:
    """
    Finds optimal routes for delivery vehicles on the humanitarian road graph,
    accounting for travel times, road vulnerability, vehicle capabilities,
    and dynamic flood/landslide blockages.
    """

    def __init__(self, network: LogisticsNetwork):
        self.network = network

    def compute_delivery_route(
        self,
        vehicle_id: str,
        destination: str,
        start_location: str = "DEPOT_CENTRAL_KITCHEN"
    ) -> Dict:
        """
        Computes route and transit estimate. If a normal vehicle cannot cross a high-flood
        road or a blocked edge, finds the fastest viable detour.
        """
        vehicle = self.network.vehicles.get(vehicle_id)
        if not vehicle:
            return {"success": False, "error": f"Vehicle {vehicle_id} not found."}

        res = self.network.find_shortest_delivery_path(
            source=start_location,
            target=destination
        )

        if not res:
            return {
                "success": False,
                "error": f"No accessible route to {destination} (possible total road cutoff)."
            }

        path, travel_time = res

        # Adjust time for vehicle speed ratio (baseline avg speed: 40 km/h)
        speed_factor = 40.0 / max(vehicle.avg_speed_kmh, 10.0)
        adjusted_time = round(travel_time * speed_factor, 2)

        return {
            "success": True,
            "vehicle_id": vehicle_id,
            "path": path,
            "estimated_transit_time_min": adjusted_time,
            "waypoints_count": len(path)
        }
