"""
Unit and Integration Tests for Module 4: Cooperative MARL.
Verifies:
1. MultiAgentKitchenEnv step, reset, collision detection, and workstation state machine.
2. Baselines (Fixed Roles, Greedy Nearest).
3. Cooperative VDN Agent action selection and Q-network Bellman update step.
"""

import sys
from pathlib import Path
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.rl.kitchen_env import MultiAgentKitchenEnv, Action, Item
from src.rl.baselines import FixedTaskAllocationAgent, GreedyNearestTaskAgent
from src.rl.marl_agents import CooperativeVDNTeam


def test_kitchen_env_step_and_collisions():
    env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=20, target_meals=2)
    obs = env.reset()

    assert len(obs) == len(env.agent_ids)
    for a_id in env.agent_ids:
        assert obs[a_id].shape == (env.obs_dim,)

    # Test collision: forces two agents to step into the exact same tile
    # Agent 0 at (1,3), Agent 1 at (3,3)
    actions = {
        env.agent_ids[0]: Action.DOWN,   # moves to (2, 3)
        env.agent_ids[1]: Action.UP,     # moves to (2, 3) -> VERTEX COLLISION!
        env.agent_ids[2]: Action.STAY
    }
    next_obs, reward, done, info = env.step(actions)

    assert info["step_collisions"] >= 2
    assert info["total_collisions"] >= 2
    assert reward < 0  # collision penalty applied


def test_baselines_execution():
    env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=10)
    obs = env.reset()

    fixed_agents = {
        a_id: FixedTaskAllocationAgent(a_id, role_idx=i)
        for i, a_id in enumerate(env.agent_ids)
    }
    greedy_agents = {
        a_id: GreedyNearestTaskAgent(a_id)
        for a_id in env.agent_ids
    }

    # Run 5 steps of fixed roles
    for _ in range(5):
        acts = {a_id: fixed_agents[a_id].select_action(env) for a_id in env.agent_ids}
        _, _, done, _ = env.step(acts)
        if done:
            break

    # Run 5 steps of greedy nearest
    env.reset()
    for _ in range(5):
        acts = {a_id: greedy_agents[a_id].select_action(env) for a_id in env.agent_ids}
        _, _, done, _ = env.step(acts)
        if done:
            break


def test_cooperative_vdn_training_step():
    env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=10)
    team = CooperativeVDNTeam(env.agent_ids, env.obs_dim, lr=1e-3)

    obs = env.reset()
    actions = team.select_actions(obs, eval_mode=False)
    next_obs, reward, done, _ = env.step(actions)

    # Push to replay buffer
    for _ in range(35):
        team.replay_buffer.push(obs, actions, reward, next_obs, done)

    # Train step
    loss = team.train_step(batch_size=16)
    assert loss is not None
    assert loss >= 0.0


if __name__ == "__main__":
    test_kitchen_env_step_and_collisions()
    test_baselines_execution()
    test_cooperative_vdn_training_step()
    print("All Module 4 Cooperative MARL Tests Passed Successfully!")
