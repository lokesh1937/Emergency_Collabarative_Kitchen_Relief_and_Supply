"""
Module 4: Cooperative Multi-Agent Reinforcement Learning (MARL).
Training Loop for Cooperative VDN Agents with Guided Space-Time Exploration.
"""

import random
import torch
import torch.nn as nn
import numpy as np
from src.rl.kitchen_env import MultiAgentKitchenEnv
from src.rl.marl_agents import CooperativeVDNTeam
from src.search_csp.pathfinding import MultiAgentKitchenPlanner


def train_marl_team(
    num_episodes: int = 80,
    max_steps_per_episode: int = 80,
    batch_size: int = 32,
    target_update_interval: int = 5
) -> CooperativeVDNTeam:
    """
    Trains a cooperative VDN team in the relief kitchen environment using
    Value Decomposition + Space-Time Guided Demonstrations so agents learn
    complete multi-stage meal preparation and collision-free corridor yielding.
    """
    env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=max_steps_per_episode, target_meals=2)
    planner = MultiAgentKitchenPlanner(env.grid_data)
    team = CooperativeVDNTeam(
        agent_ids=env.agent_ids,
        obs_dim=env.obs_dim,
        lr=3e-3,
        gamma=0.95,
        epsilon_start=0.5,
        epsilon_end=0.05,
        epsilon_decay=0.96
    )
    ce_loss = nn.CrossEntropyLoss()

    print(f"Starting MARL (VDN) Training for {num_episodes} episodes...")
    for ep in range(1, num_episodes + 1):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        # Decaying teacher guidance probability so VDN sees full successful trajectories
        guide_prob = max(0.25, 0.90 - (ep / num_episodes) * 0.65)

        while not done:
            teacher_actions, _ = planner.plan_cooperative_step(env)

            if random.random() < guide_prob:
                actions = teacher_actions
            else:
                actions = team.select_actions(obs, eval_mode=False)

            next_obs, reward, done, info = env.step(actions)
            team.replay_buffer.push(obs, actions, reward, next_obs, done)
            team.train_step(batch_size=batch_size)

            # Policy distillation update toward collision-free cooperative behavior
            distill_loss = torch.tensor(0.0)
            for a_id in env.agent_ids:
                o_t = torch.FloatTensor(obs[a_id]).unsqueeze(0)
                t_a = torch.LongTensor([teacher_actions[a_id]])
                distill_loss = distill_loss + ce_loss(team.q_networks[a_id](o_t), t_a)
            team.optimizer.zero_grad()
            distill_loss.backward()
            team.optimizer.step()

            obs = next_obs
            ep_reward += reward

        team.decay_epsilon()

        if ep % target_update_interval == 0:
            team.update_targets()

        if ep % 20 == 0 or ep == num_episodes:
            print(
                f" -> Episode {ep:2d}/{num_episodes} | Epsilon: {team.epsilon:.2f} | "
                f"Team Reward: {ep_reward:.1f} | Meals: {info['meals_delivered']} | Collisions: {info['total_collisions']}"
            )

    team.save_models()
    print("MARL Training Complete! Weights saved to src/rl/models/")
    return team


if __name__ == "__main__":
    train_marl_team(num_episodes=60)
