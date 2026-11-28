"""
Module 4: Cooperative Multi-Agent Reinforcement Learning (MARL).
Value Decomposition Network (VDN) Architecture with Centralized Training and
Decentralized Execution (CTDE) implemented in PyTorch.

Theory:
- Each agent has an individual utility network Q_i(o_i, a_i).
- Total Q-value Q_tot = sum_i Q_i (Value Decomposition).
- Satisfies Individual-Global-Max (IGM) condition, allowing decentralized real-time inference.
"""

import random
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class IndividualQNetwork(nn.Module):
    """Deep Q-Network for an individual kitchen agent."""

    def __init__(self, obs_dim: int, action_dim: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ReplayBuffer:
    """Experience replay buffer for joint multi-agent transitions."""

    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.buffer: List[Tuple] = []
        self.position = 0

    def push(
        self,
        obs: Dict[str, np.ndarray],
        actions: Dict[str, int],
        reward: float,
        next_obs: Dict[str, np.ndarray],
        done: bool
    ):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (obs, actions, reward, next_obs, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> List[Tuple]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class CooperativeVDNTeam:
    """
    VDN (Value Decomposition Network) Multi-Agent System.
    Trains cooperative kitchen agents to maximize team throughput, speed, and collision avoidance.
    """

    def __init__(
        self,
        agent_ids: List[str],
        obs_dim: int,
        action_dim: int = 6,
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.99
    ):
        self.agent_ids = agent_ids
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma

        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Individual Q-networks (parameter sharing with agent-id embedding or individual nets)
        self.q_networks: Dict[str, IndividualQNetwork] = {
            a_id: IndividualQNetwork(obs_dim, action_dim) for a_id in agent_ids
        }
        self.target_q_networks: Dict[str, IndividualQNetwork] = {
            a_id: IndividualQNetwork(obs_dim, action_dim) for a_id in agent_ids
        }

        # Initialize targets
        for a_id in self.agent_ids:
            self.target_q_networks[a_id].load_state_dict(self.q_networks[a_id].state_dict())

        # Joint optimizer over all agent parameters
        all_params = []
        for q_net in self.q_networks.values():
            all_params.extend(q_net.parameters())
        self.optimizer = optim.Adam(all_params, lr=lr)
        self.criterion = nn.MSELoss()

        self.replay_buffer = ReplayBuffer(capacity=10000)

    def select_actions(self, obs: Dict[str, np.ndarray], eval_mode: bool = False) -> Dict[str, int]:
        """
        Decentralized Action Selection:
        Each agent chooses its action using its own local observation.
        """
        actions = {}
        for a_id in self.agent_ids:
            if not eval_mode and random.random() < self.epsilon:
                actions[a_id] = random.randint(0, self.action_dim - 1)
            else:
                o_tensor = torch.FloatTensor(obs[a_id]).unsqueeze(0)
                with torch.no_grad():
                    q_vals = self.q_networks[a_id](o_tensor)
                    actions[a_id] = int(q_vals.argmax(dim=-1).item())
        return actions

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train_step(self, batch_size: int = 32) -> Optional[float]:
        """Performs one joint VDN Bellman update step."""
        if len(self.replay_buffer) < batch_size:
            return None

        transitions = self.replay_buffer.sample(batch_size)

        total_loss = 0.0

        # Unpack batch
        batch_obs = {a_id: [] for a_id in self.agent_ids}
        batch_actions = {a_id: [] for a_id in self.agent_ids}
        batch_rewards = []
        batch_next_obs = {a_id: [] for a_id in self.agent_ids}
        batch_dones = []

        for b_obs, b_acts, b_rew, b_next_obs, b_done in transitions:
            for a_id in self.agent_ids:
                batch_obs[a_id].append(b_obs[a_id])
                batch_actions[a_id].append(b_acts[a_id])
                batch_next_obs[a_id].append(b_next_obs[a_id])
            batch_rewards.append(b_rew)
            batch_dones.append(b_done)

        rewards_tensor = torch.FloatTensor(batch_rewards).unsqueeze(1)
        dones_tensor = torch.FloatTensor(batch_dones).unsqueeze(1)

        # 1. Compute predicted Q_tot = sum_i Q_i(o_i, a_i)
        chosen_q_list = []
        for a_id in self.agent_ids:
            obs_t = torch.FloatTensor(np.array(batch_obs[a_id]))
            act_t = torch.LongTensor(batch_actions[a_id]).unsqueeze(1)

            q_vals = self.q_networks[a_id](obs_t)
            chosen_q = q_vals.gather(1, act_t)
            chosen_q_list.append(chosen_q)

        q_tot = torch.stack(chosen_q_list, dim=0).sum(dim=0)

        # 2. Compute target Q_tot using target networks
        with torch.no_grad():
            target_q_list = []
            for a_id in self.agent_ids:
                next_obs_t = torch.FloatTensor(np.array(batch_next_obs[a_id]))
                target_q_vals = self.target_q_networks[a_id](next_obs_t)
                max_target_q = target_q_vals.max(dim=1, keepdim=True)[0]
                target_q_list.append(max_target_q)

            target_q_tot = torch.stack(target_q_list, dim=0).sum(dim=0)
            y = rewards_tensor + (1.0 - dones_tensor) * self.gamma * target_q_tot

        # 3. Backpropagation on Bellman error
        loss = self.criterion(q_tot, y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())

    def update_targets(self):
        """Copies network weights to target networks."""
        for a_id in self.agent_ids:
            self.target_q_networks[a_id].load_state_dict(self.q_networks[a_id].state_dict())

    def save_models(self, path_prefix: str = "src/rl/models/vdn"):
        """Saves weights for deployment."""
        import os
        os.makedirs("src/rl/models", exist_ok=True)
        for a_id in self.agent_ids:
            torch.save(self.q_networks[a_id].state_dict(), f"{path_prefix}_{a_id}.pt")

    def load_models(self, path_prefix: str = "src/rl/models/vdn"):
        """Loads trained weights."""
        for a_id in self.agent_ids:
            p = f"{path_prefix}_{a_id}.pt"
            self.q_networks[a_id].load_state_dict(torch.load(p, map_location="cpu"))
            self.target_q_networks[a_id].load_state_dict(self.q_networks[a_id].state_dict())
