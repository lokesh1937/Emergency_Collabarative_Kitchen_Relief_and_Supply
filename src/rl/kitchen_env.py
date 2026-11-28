"""
Module 4: Cooperative Multi-Agent Reinforcement Learning (MARL)
Gym-style Multi-Agent Kitchen Environment.

Features:
- Multi-agent coordination with physical collision detection (vertex and edge collisions).
- Workstation state tracking: Pantry, Sink, Cutting Board, Stove, and Dispatch Counter.
- Item state transitions: RAW_VEG -> WASHED_VEG -> CHOPPED_VEG -> COOKED_STEW -> DELIVERED.
- Stove cooking timer with overcooking/waste penalty.
- Team multi-objective reward balancing completion, speed, collision avoidance, and food waste.
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from src.utils.data_loader import load_kitchen_layout


# Discrete Action Enum
class Action:
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    STAY = 4
    INTERACT = 5

    ALL = [UP, DOWN, LEFT, RIGHT, STAY, INTERACT]
    NAMES = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT", 4: "STAY", 5: "INTERACT"}
    DELTAS = {
        0: (-1, 0),  # UP
        1: (1, 0),   # DOWN
        2: (0, -1),  # LEFT
        3: (0, 1),   # RIGHT
        4: (0, 0),   # STAY
        5: (0, 0)    # INTERACT
    }


# Item Types
class Item:
    NONE = 0
    RAW_VEG = 1
    WASHED_VEG = 2
    CHOPPED_VEG = 3
    RAW_LENTILS = 4
    COOKED_STEW = 5
    PACKED_MEAL = 6

    NAMES = {
        0: "empty",
        1: "raw_veg",
        2: "washed_veg",
        3: "chopped_veg",
        4: "raw_lentils",
        5: "cooked_stew",
        6: "packed_meal"
    }


class MultiAgentKitchenEnv:
    """
    Cooperative Multi-Agent Kitchen Environment compatible with MARL training.
    """

    def __init__(self, layout_name: str = "cramped_relief_tent", max_steps: int = 120, target_meals: int = 5):
        self.layout_name = layout_name
        self.max_steps = max_steps
        self.target_meals = target_meals

        # Load layout definition
        self.grid_data = load_kitchen_layout(layout_name)
        self.height = self.grid_data.height
        self.width = self.grid_data.width
        self.grid = self.grid_data.grid

        # Agents
        self.agent_ids = [a.id for a in self.grid_data.agents.values()]
        self.num_agents = len(self.agent_ids)

        # Workstations coordinates and types
        self.workstations = {}
        for w_id, w in self.grid_data.workstations.items():
            self.workstations[w.coord] = {
                "id": w_id,
                "type": w.type,
                "capacity": w.capacity,
                "access_points": w.access_points,
                "state": "idle",
                "contents": Item.NONE,
                "timer": 0
            }

        # Observation and Action dimensions
        # Action space: 6 discrete actions per agent
        self.action_space_dim = 6
        # Observation feature vector size per agent
        # [self_pos(2), self_held(1), other_agents_pos(2*(N-1)), workstations_state(12), progress(2)]
        self.obs_dim = 2 + 1 + 2 * (self.num_agents - 1) + 12 + 2

        self.reset()

    def reset(self) -> Dict[str, np.ndarray]:
        """Resets the environment to initial disaster relief state."""
        self.current_step = 0
        self.meals_delivered = 0
        self.total_collisions = 0
        self.total_food_waste = 0

        # Reset agents state: pos, held_item, facing_dir
        self.agent_states: Dict[str, Dict[str, Any]] = {}
        default_agents = list(self.grid_data.agents.values())

        for idx, agent_id in enumerate(self.agent_ids):
            init_coord = default_agents[idx].coord
            self.agent_states[agent_id] = {
                "pos": list(init_coord),
                "held": Item.NONE,
                "facing": (-1, 0)  # default facing UP
            }

        # Reset workstations
        for coord in self.workstations:
            self.workstations[coord]["contents"] = Item.NONE
            self.workstations[coord]["timer"] = 0
            self.workstations[coord]["state"] = "idle"

        return self.get_observations()

    def get_adjacent_workstation(self, pos: List[int]) -> Optional[Tuple[int, int]]:
        """Returns the coordinate of an adjacent workstation if any, checking 4 neighbors."""
        r, c = pos
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (r + dr, c + dc)
            if neighbor in self.workstations:
                return neighbor
        return None

    def step(self, actions: Dict[str, int]) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        """
        Executes one joint action step for all agents.
        Returns: (observations, team_reward, done, info)
        """
        self.current_step += 1
        step_reward = 0.0
        step_collisions = 0
        step_waste = 0
        step_meals_delivered = 0
        subtask_rewards = 0.0
        idle_agents = 0

        # -------------------------------------------------------------
        # 1. MOVEMENT & COLLISION RESOLUTION
        # -------------------------------------------------------------
        old_positions = {a_id: tuple(self.agent_states[a_id]["pos"]) for a_id in self.agent_ids}
        intended_positions = {}

        for a_id in self.agent_ids:
            act = actions.get(a_id, Action.STAY)
            cur_r, cur_c = self.agent_states[a_id]["pos"]

            if act in [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT]:
                dr, dc = Action.DELTAS[act]
                self.agent_states[a_id]["facing"] = (dr, dc)
                nr, nc = cur_r + dr, cur_c + dc

                # Check grid boundary and walls
                if 0 <= nr < self.height and 0 <= nc < self.width and self.grid[nr][nc] == ".":
                    intended_positions[a_id] = (nr, nc)
                else:
                    intended_positions[a_id] = (cur_r, cur_c)  # wall bump
            else:
                intended_positions[a_id] = (cur_r, cur_c)
                if act == Action.STAY:
                    idle_agents += 1

        # Check Vertex Collisions: two agents trying to occupy the same tile
        pos_counts: Dict[Tuple[int, int], List[str]] = {}
        for a_id, pos in intended_positions.items():
            pos_counts.setdefault(pos, []).append(a_id)

        actual_positions = {}
        for pos, claimants in pos_counts.items():
            if len(claimants) > 1:
                # Vertex collision! All colliding agents stay at old positions
                step_collisions += len(claimants)
                for a_id in claimants:
                    actual_positions[a_id] = old_positions[a_id]
            else:
                actual_positions[claimants[0]] = pos

        # Check Edge-Swap Collisions: Agent A moving to B's pos while B moves to A's
        for i in range(len(self.agent_ids)):
            for j in range(i + 1, len(self.agent_ids)):
                id_a, id_b = self.agent_ids[i], self.agent_ids[j]
                if intended_positions[id_a] == old_positions[id_b] and intended_positions[id_b] == old_positions[id_a]:
                    # Edge collision!
                    step_collisions += 2
                    actual_positions[id_a] = old_positions[id_a]
                    actual_positions[id_b] = old_positions[id_b]

        # Commit resolved positions
        for a_id in self.agent_ids:
            self.agent_states[a_id]["pos"] = list(actual_positions[a_id])

        # -------------------------------------------------------------
        # 2. INTERACTION RESOLUTION (Workstation State Machine)
        # -------------------------------------------------------------
        for a_id in self.agent_ids:
            if actions.get(a_id, Action.STAY) == Action.INTERACT:
                cur_pos = self.agent_states[a_id]["pos"]
                target_station_coord = self.get_adjacent_workstation(cur_pos)

                if target_station_coord:
                    station = self.workstations[target_station_coord]
                    st_type = station["type"]
                    held = self.agent_states[a_id]["held"]

                    # A. PANTRY / STORAGE (I)
                    if st_type in ["pantry", "ingredient_pantry_storage"]:
                        if held == Item.NONE:
                            self.agent_states[a_id]["held"] = Item.RAW_VEG
                            subtask_rewards += 1.0  # gathered ingredient

                    # B. SINK (K) -> WASHING
                    elif st_type in ["sink", "washing_sink_station"]:
                        if held == Item.RAW_VEG and station["contents"] == Item.NONE:
                            # Place veg in sink
                            station["contents"] = Item.RAW_VEG
                            station["timer"] = 2  # takes 2 ticks to wash
                            self.agent_states[a_id]["held"] = Item.NONE
                        elif held == Item.NONE and station["contents"] == Item.WASHED_VEG:
                            # Pick up washed veg
                            self.agent_states[a_id]["held"] = Item.WASHED_VEG
                            station["contents"] = Item.NONE

                    # C. CUTTING STATION (C) -> CHOPPING
                    elif st_type in ["cutting_station", "cutting_prep_station"]:
                        if held == Item.WASHED_VEG and station["contents"] == Item.NONE:
                            station["contents"] = Item.WASHED_VEG
                            station["timer"] = 3  # takes 3 ticks to chop
                            self.agent_states[a_id]["held"] = Item.NONE
                        elif held == Item.NONE and station["contents"] == Item.CHOPPED_VEG:
                            self.agent_states[a_id]["held"] = Item.CHOPPED_VEG
                            station["contents"] = Item.NONE

                    # D. STOVE (S) -> SIMMERING / COOKING
                    elif st_type in ["stove", "cooking_station_stove"]:
                        if held == Item.CHOPPED_VEG and station["contents"] == Item.NONE:
                            station["contents"] = Item.CHOPPED_VEG
                            station["timer"] = 5  # takes 5 ticks to simmer
                            self.agent_states[a_id]["held"] = Item.NONE
                            subtask_rewards += 2.0  # started pot
                        elif held == Item.NONE and station["contents"] == Item.COOKED_STEW:
                            self.agent_states[a_id]["held"] = Item.COOKED_STEW
                            station["contents"] = Item.NONE
                            subtask_rewards += 3.0  # retrieved cooked stew

                    # E. PACKAGING / DISPATCH COUNTER (P / D) -> DELIVERY
                    elif st_type in ["delivery_counter", "dispatch_delivery_counter", "packaging_station"]:
                        if held == Item.COOKED_STEW:
                            self.agent_states[a_id]["held"] = Item.NONE
                            step_meals_delivered += 1
                            self.meals_delivered += 1
                            subtask_rewards += 50.0  # MAJOR TEAM REWARD!

        # -------------------------------------------------------------
        # 3. WORKSTATION AUTOMATIC PROCESS TIMERS & BURN HAZARDS
        # -------------------------------------------------------------
        for coord, st in self.workstations.items():
            # Sink washing
            if st["type"] in ["sink", "washing_sink_station"] and st["contents"] == Item.RAW_VEG:
                if st["timer"] > 0:
                    st["timer"] -= 1
                    if st["timer"] == 0:
                        st["contents"] = Item.WASHED_VEG

            # Cutting board chopping
            elif st["type"] in ["cutting_station", "cutting_prep_station"] and st["contents"] == Item.WASHED_VEG:
                if st["timer"] > 0:
                    st["timer"] -= 1
                    if st["timer"] == 0:
                        st["contents"] = Item.CHOPPED_VEG

            # Stove cooking & overcooking hazard
            elif st["type"] in ["stove", "cooking_station_stove"]:
                if st["contents"] == Item.CHOPPED_VEG:
                    st["timer"] -= 1
                    if st["timer"] <= 0:
                        st["contents"] = Item.COOKED_STEW
                        st["timer"] = -10  # window before burning

                elif st["contents"] == Item.COOKED_STEW:
                    st["timer"] -= 1
                    if st["timer"] < -25:  # Left on stove too long without pickup!
                        st["contents"] = Item.NONE  # Burned into charcoal!
                        step_waste += 1
                        self.total_food_waste += 1

        # -------------------------------------------------------------
        # 4. MULTI-OBJECTIVE TEAM REWARD CALCULATION
        # -------------------------------------------------------------
        # R = +50*Delivered + Subtasks - 0.1*Step - 2.0*Collisions - 5.0*Waste - 0.2*Idle
        step_reward = (
            subtask_rewards
            - 0.1  # small time-penalty encouraging speed
            - 2.0 * step_collisions
            - 5.0 * step_waste
            - 0.2 * idle_agents
        )

        self.total_collisions += step_collisions

        done = (self.meals_delivered >= self.target_meals) or (self.current_step >= self.max_steps)

        info = {
            "current_step": self.current_step,
            "meals_delivered": self.meals_delivered,
            "step_collisions": step_collisions,
            "total_collisions": self.total_collisions,
            "step_waste": step_waste,
            "total_food_waste": self.total_food_waste,
            "success": self.meals_delivered >= self.target_meals
        }

        return self.get_observations(), float(step_reward), done, info

    def get_observations(self) -> Dict[str, np.ndarray]:
        """
        Constructs normalized feature vectors for each agent.
        Features per agent:
        - Own normalized pos (r/H, c/W) [2]
        - Own held item normalized [1]
        - Other agents' pos [2 * (N - 1)]
        - Workstation occupancy / timers [12]
        - Global status: [meals_delivered / target, current_step / max_steps] [2]
        """
        obs = {}
        for a_id in self.agent_ids:
            feat = []

            # 1. Own pos
            pos = self.agent_states[a_id]["pos"]
            feat.extend([pos[0] / self.height, pos[1] / self.width])

            # 2. Own held item
            feat.append(self.agent_states[a_id]["held"] / 6.0)

            # 3. Other agents positions
            for other_id in self.agent_ids:
                if other_id != a_id:
                    o_pos = self.agent_states[other_id]["pos"]
                    feat.extend([o_pos[0] / self.height, o_pos[1] / self.width])

            # 4. Workstations status (sample up to 6 stations, 2 features each: content, timer)
            st_feats = []
            for coord, st in list(self.workstations.items())[:6]:
                st_feats.extend([st["contents"] / 6.0, max(0, st["timer"]) / 10.0])
            while len(st_feats) < 12:
                st_feats.extend([0.0, 0.0])
            feat.extend(st_feats)

            # 5. Global progress
            feat.extend([
                min(1.0, self.meals_delivered / max(1, self.target_meals)),
                min(1.0, self.current_step / max(1, self.max_steps))
            ])

            obs[a_id] = np.array(feat, dtype=np.float32)

        return obs
