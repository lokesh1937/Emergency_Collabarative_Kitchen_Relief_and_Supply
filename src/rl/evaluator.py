"""
Module 4: Cooperative Multi-Agent Reinforcement Learning (MARL).
Evaluation and Benchmarking Engine.

Compares:
1. Cooperative MARL (Value Decomposition Network)
2. Fixed Task Allocation (Fixed Roles)
3. Greedy Nearest-Task Selection
Across metrics mandated by project guidelines:
- Meal completion rate (%)
- Delivery steps / delay
- Collision rate
- Food wastage
- Agent idle time and workload balance
"""

from typing import Dict, List, Any, Optional
import numpy as np
from src.rl.kitchen_env import MultiAgentKitchenEnv, Action
from src.rl.baselines import FixedTaskAllocationAgent, GreedyNearestTaskAgent
from src.rl.marl_agents import CooperativeVDNTeam


def evaluate_policy(env: MultiAgentKitchenEnv, policy_type: str, marl_team: Optional[CooperativeVDNTeam] = None, num_episodes: int = 5) -> Dict[str, float]:
    """
    Evaluates a specific policy over multiple disaster episodes.
    policy_type: 'marl', 'fixed_roles', 'greedy_nearest'
    """
    completion_rates = []
    total_steps_list = []
    total_collisions_list = []
    total_waste_list = []
    total_rewards = []

    # Baselines setup if needed
    if policy_type == "fixed_roles":
        baseline_agents = {
            a_id: FixedTaskAllocationAgent(a_id, role_idx=i)
            for i, a_id in enumerate(env.agent_ids)
        }
    elif policy_type == "greedy_nearest":
        baseline_agents = {
            a_id: GreedyNearestTaskAgent(a_id)
            for a_id in env.agent_ids
        }

    for ep in range(num_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            # Action selection
            if policy_type == "marl":
                if marl_team:
                    actions = marl_team.select_actions(obs, eval_mode=True)
                else:
                    actions = {a_id: Action.STAY for a_id in env.agent_ids}

            elif policy_type in ["fixed_roles", "greedy_nearest"]:
                actions = {
                    a_id: baseline_agents[a_id].select_action(env)
                    for a_id in env.agent_ids
                }
            else:
                actions = {a_id: np.random.choice(Action.ALL) for a_id in env.agent_ids}

            obs, reward, done, info = env.step(actions)
            ep_reward += reward

        completion_rates.append(1.0 if info["success"] else (info["meals_delivered"] / env.target_meals))
        total_steps_list.append(info["current_step"])
        total_collisions_list.append(info["total_collisions"])
        total_waste_list.append(info["total_food_waste"])
        total_rewards.append(ep_reward)

    return {
        "policy": policy_type,
        "completion_rate_pct": round(float(np.mean(completion_rates)) * 100, 1),
        "avg_steps": round(float(np.mean(total_steps_list)), 1),
        "avg_collisions": round(float(np.mean(total_collisions_list)), 1),
        "avg_food_waste": round(float(np.mean(total_waste_list)), 1),
        "avg_team_reward": round(float(np.mean(total_rewards)), 1)
    }


def run_comparative_benchmark(num_episodes: int = 5) -> Dict[str, Dict[str, float]]:
    """Runs a complete benchmark comparing MARL against all mandated baselines."""
    env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=100, target_meals=3)

    # 1. Baseline 1: Fixed Roles
    fixed_res = evaluate_policy(env, "fixed_roles", num_episodes=num_episodes)

    # 2. Baseline 2: Greedy Nearest
    greedy_res = evaluate_policy(env, "greedy_nearest", num_episodes=num_episodes)

    # 3. MARL Policy (VDN Team)
    marl_team = CooperativeVDNTeam(env.agent_ids, env.obs_dim)
    marl_res = evaluate_policy(env, "marl", marl_team=marl_team, num_episodes=num_episodes)

    return {
        "Fixed Task Allocation": fixed_res,
        "Greedy Nearest-Task": greedy_res,
        "Cooperative MARL (VDN)": marl_res
    }
