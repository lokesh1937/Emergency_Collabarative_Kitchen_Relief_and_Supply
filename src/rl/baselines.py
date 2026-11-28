"""
Module 4: Cooperative Multi-Agent Reinforcement Learning (MARL)
Rule-based Heuristic Baselines for Mandatory Empirical Comparison.

Mandated by project guidelines:
1. Fixed Task Allocation: Rigidly assigns roles (Chef 1 = Prep, Chef 2 = Cook, Agent 3 = Deliver).
2. Greedy Nearest-Task Selection: Agents greedily target the closest pending workstation.
3. Random / Uncoordinated Agents: Serves as a lower bound.
"""

from collections import deque
from typing import Dict, List, Tuple, Optional
import numpy as np
from src.rl.kitchen_env import Action, Item, MultiAgentKitchenEnv


def bfs_next_action(grid: List[str], current: Tuple[int, int], target: Tuple[int, int]) -> int:
    """Finds the next discrete action to take along the shortest walkable path to target."""
    if current == target:
        return Action.STAY

    height = len(grid)
    width = len(grid[0])
    queue = deque([[current]])
    visited = {current}

    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == target:
            first_step = path[1]
            dr = first_step[0] - current[0]
            dc = first_step[1] - current[1]
            for act, delta in Action.DELTAS.items():
                if delta == (dr, dc):
                    return act
            return Action.STAY

        r, c = node
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and grid[nr][nc] == "." and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append(path + [(nr, nc)])

    return Action.STAY


class RandomAgent:
    """Uncoordinated agent selecting random actions."""
    def __init__(self, agent_id: str):
        self.agent_id = agent_id

    def select_action(self, obs: np.ndarray) -> int:
        return int(np.random.choice(Action.ALL))


class FixedTaskAllocationAgent:
    """
    Fixed Roles Baseline:
    - chef_1: Prep specialist (Fetches raw veg from Pantry -> Washes at Sink -> Chops at Cutting Board).
    - chef_2: Cook specialist (Takes chopped veg -> Simmers on Stove).
    - logistics_agent_1 / packager: Runner (Takes cooked stew from Stove -> Dispatches at Counter).
    """

    def __init__(self, agent_id: str, role_idx: int):
        self.agent_id = agent_id
        self.role_idx = role_idx  # 0: Prep, 1: Cook, 2: Deliver

    def select_action(self, env: MultiAgentKitchenEnv) -> int:
        state = env.agent_states[self.agent_id]
        cur_pos = tuple(state["pos"])
        held = state["held"]

        # Workstation access points in 7x7 layout
        pantry_access = (1, 2)
        sink_access = (5, 2)
        cutting_access = (3, 2)
        stove_access = (1, 4)
        delivery_access = (5, 4)

        # ROLE 0: PREP SPECIALIST (Chef 1)
        if self.role_idx == 0:
            if held == Item.NONE:
                cut_st = env.workstations.get((3, 1))
                sink_st = env.workstations.get((5, 1))

                # If cutting board has chopped veg, clear the space for Chef 2 and fetch next ingredient
                if cut_st and cut_st["contents"] == Item.CHOPPED_VEG:
                    if cur_pos == pantry_access:
                        return Action.INTERACT
                    return bfs_next_action(env.grid, cur_pos, pantry_access)

                # Check if sink has washed veg ready
                if sink_st and sink_st["contents"] == Item.WASHED_VEG:
                    if cur_pos == sink_access:
                        return Action.INTERACT
                    return bfs_next_action(env.grid, cur_pos, sink_access)

                # Check if cutting board needs washed veg
                if cut_st and cut_st["contents"] == Item.NONE:
                    # Go fetch raw veg from pantry
                    if cur_pos == pantry_access:
                        return Action.INTERACT
                    return bfs_next_action(env.grid, cur_pos, pantry_access)

                # Wait near cutting board if everything is currently busy
                return bfs_next_action(env.grid, cur_pos, cutting_access)

            elif held == Item.RAW_VEG:
                # Deliver to sink
                if cur_pos == sink_access:
                    return Action.INTERACT
                return bfs_next_action(env.grid, cur_pos, sink_access)

            elif held == Item.WASHED_VEG:
                # Deliver to cutting board
                if cur_pos == cutting_access:
                    return Action.INTERACT
                return bfs_next_action(env.grid, cur_pos, cutting_access)

            elif held == Item.CHOPPED_VEG:
                # Hand off directly to stove
                if cur_pos == stove_access:
                    return Action.INTERACT
                return bfs_next_action(env.grid, cur_pos, stove_access)

        # ROLE 1: COOK SPECIALIST (Chef 2)
        elif self.role_idx == 1:
            if held == Item.NONE:
                cut_st = env.workstations.get((3, 1))
                stove_st = env.workstations.get((1, 5))

                # Pick up chopped veg from cutting board if stove is free
                if cut_st and cut_st["contents"] == Item.CHOPPED_VEG:
                    if stove_st and stove_st["contents"] == Item.NONE:
                        if cur_pos == cutting_access:
                            return Action.INTERACT
                        return bfs_next_action(env.grid, cur_pos, cutting_access)

                # Check if stew is cooked and ready for dispatch
                if stove_st and stove_st["contents"] == Item.COOKED_STEW:
                    if cur_pos == stove_access:
                        return Action.INTERACT
                    return bfs_next_action(env.grid, cur_pos, stove_access)

                # Stand near stove access
                return bfs_next_action(env.grid, cur_pos, stove_access)

            elif held == Item.CHOPPED_VEG:
                # Drop in stove pot
                if cur_pos == stove_access:
                    return Action.INTERACT
                return bfs_next_action(env.grid, cur_pos, stove_access)

            elif held == Item.COOKED_STEW:
                # Deliver to dispatch counter
                if cur_pos == delivery_access:
                    return Action.INTERACT
                return bfs_next_action(env.grid, cur_pos, delivery_access)

        # ROLE 2: RUNNER / DELIVERY (Packager)
        else:
            if held == Item.NONE:
                stove_st = env.workstations.get((1, 5))
                if stove_st and stove_st["contents"] == Item.COOKED_STEW:
                    if cur_pos == stove_access:
                        return Action.INTERACT
                    return bfs_next_action(env.grid, cur_pos, stove_access)

                # Wait near delivery counter
                return bfs_next_action(env.grid, cur_pos, delivery_access)

            elif held == Item.COOKED_STEW:
                if cur_pos == delivery_access:
                    return Action.INTERACT
                return bfs_next_action(env.grid, cur_pos, delivery_access)

        return Action.STAY


class GreedyNearestTaskAgent:
    """
    Greedy Nearest-Task Baseline:
    Scans all pending tasks and navigates to the closest workstation with work.
    Subject to corridor contention and lack of coordination.
    """

    def __init__(self, agent_id: str):
        self.agent_id = agent_id

    def _manhattan(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> int:
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def select_action(self, env: MultiAgentKitchenEnv) -> int:
        state = env.agent_states[self.agent_id]
        cur_pos = tuple(state["pos"])
        held = state["held"]

        # Workstation access points
        pantry_access = (1, 2)
        sink_access = (5, 2)
        cutting_access = (3, 2)
        stove_access = (1, 4)
        delivery_access = (5, 4)

        if held == Item.COOKED_STEW:
            if cur_pos == delivery_access:
                return Action.INTERACT
            return bfs_next_action(env.grid, cur_pos, delivery_access)

        if held == Item.CHOPPED_VEG:
            if cur_pos == stove_access:
                return Action.INTERACT
            return bfs_next_action(env.grid, cur_pos, stove_access)

        if held == Item.WASHED_VEG:
            if cur_pos == cutting_access:
                return Action.INTERACT
            return bfs_next_action(env.grid, cur_pos, cutting_access)

        if held == Item.RAW_VEG:
            if cur_pos == sink_access:
                return Action.INTERACT
            return bfs_next_action(env.grid, cur_pos, sink_access)

        # Hands empty: greedily find closest station with work
        actionable_stations = []

        # 1. Ready stew on stove
        stove_st = env.workstations.get((1, 5))
        if stove_st and stove_st["contents"] == Item.COOKED_STEW:
            actionable_stations.append(stove_access)

        # 2. Ready chopped veg
        cut_st = env.workstations.get((3, 1))
        if cut_st and cut_st["contents"] == Item.CHOPPED_VEG:
            actionable_stations.append(cutting_access)

        # 3. Ready washed veg
        sink_st = env.workstations.get((5, 1))
        if sink_st and sink_st["contents"] == Item.WASHED_VEG:
            actionable_stations.append(sink_access)

        # 4. Pantry is always available
        actionable_stations.append(pantry_access)

        # Pick nearest
        actionable_stations.sort(key=lambda p: self._manhattan(cur_pos, p))
        nearest = actionable_stations[0]

        if cur_pos == nearest:
            return Action.INTERACT
        return bfs_next_action(env.grid, cur_pos, nearest)
