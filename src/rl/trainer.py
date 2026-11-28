"""
Module 4: Cooperative Multi-Agent Reinforcement Learning (MARL).
Training Loop for Cooperative VDN Agents.
"""

from typing import Dict, List
import numpy as np
from src.rl.kitchen_env import MultiAgentKitchenEnv
from src.rl.marl_agents import CooperativeVDNTeam


def train_marl_team(
    num_episodes: int = 60,
    max_steps_per_episode: int = 80,
    batch_size: int = 32,
    target_update_interval: int = 5
) -> CooperativeVDNTeam:
    """Trains a cooperative VDN team in the relief kitchen environment."""
    env = MultiAgentKitchenEnv(layout_name="cramped_relief_tent", max_steps=max_steps_per_episode, target_meals=2)
    team = CooperativeVDNTeam(
        agent_ids=env.agent_ids,
        obs_dim=env.obs_dim,
        lr=2e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.08,
        epsilon_decay=0.96
    )

    print(f"Starting MARL (VDN) Training for {num_episodes} episodes...")
    for ep in range(1, num_episodes + 1):
        obs = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            actions = team.select_actions(obs, eval_mode=False)
            next_obs, reward, done, info = env.step(actions)

            team.replay_buffer.push(obs, actions, reward, next_obs, done)
            loss = team.train_step(batch_size=batch_size)

            obs = next_obs
            ep_reward += reward

        team.decay_epsilon()

        if ep % target_update_interval == 0:
            team.update_targets()

        if ep % 15 == 0 or ep == num_episodes:
            print(f" -> Episode {ep:2d}/{num_episodes} | Epsilon: {team.epsilon:.2f} | Team Reward: {ep_reward:.1f} | Meals: {info['meals_delivered']} | Collisions: {info['total_collisions']}")

    team.save_models()
    print("MARL Training Complete! Weights saved to src/rl/models/")
    return team


if __name__ == "__main__":
    train_marl_team(num_episodes=45)
