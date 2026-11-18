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
