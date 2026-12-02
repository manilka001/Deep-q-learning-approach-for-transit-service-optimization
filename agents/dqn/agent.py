
"""
Deep Q-Network agent for transit network and frequency optimization.

Combines:
    - StateEncoder
    - ActionEncoder
    - QNetwork
    - ReplayBuffer
    - DQNConfig

The agent does not modify the transit environment.
"""

import random
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from transit_rl.environment.actions import Action

from transit_rl.agents.dqn.config import DQNConfig
from transit_rl.agents.dqn.q_network import QNetwork
from transit_rl.agents.dqn.replay_buffer import ReplayBuffer


class DQNAgent:

    def __init__(
        self,
        state_dim: int,
        state_encoder,
        action_encoder,
        config: Optional[DQNConfig] = None,
        device: Optional[str] = None,
    ):
        self.config = config or DQNConfig()
        self.config.validate()

        if state_dim <= 0:
            raise ValueError("state_dim must be positive.")

        self.state_encoder = state_encoder
        self.action_encoder = action_encoder

        self.state_dim = state_dim
        self.action_dim = action_encoder.num_actions

        # Device selection
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Reproducibility
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)

        self.random = random.Random(self.config.seed)

        # Online network
        self.online_network = QNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim_1=self.config.hidden_dim_1,
            hidden_dim_2=self.config.hidden_dim_2,
        ).to(self.device)

        # Target network
        self.target_network = QNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim_1=self.config.hidden_dim_1,
            hidden_dim_2=self.config.hidden_dim_2,
        ).to(self.device)

        # Initially, both networks have identical weights.
        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(
            self.online_network.parameters(),
            lr=self.config.learning_rate,
        )

        # Experience replay
        self.replay_buffer = ReplayBuffer(
            capacity=self.config.replay_buffer_capacity,
            seed=self.config.seed,
        )

        # Counters
        self.total_steps = 0
        self.gradient_steps = 0

    # ---------------------------------------------------------
    # Exploration
    # ---------------------------------------------------------

    @property
    def epsilon(self) -> float:
        """Linearly decay epsilon according to environment steps."""

        progress = min(
            self.total_steps / self.config.epsilon_decay_steps,
            1.0,
        )

        return (
            self.config.epsilon_start
            + progress
            * (self.config.epsilon_end - self.config.epsilon_start)
        )

    # ---------------------------------------------------------
    # State encoding
    # ---------------------------------------------------------

    def _encode_state(self, state) -> np.ndarray:
        """Convert an environment state into a neural-network vector."""

        encoded = np.asarray(
            self.state_encoder.encode(state),
            dtype=np.float32,
        )

        if encoded.shape != (self.state_dim,):
            raise ValueError(
                f"Expected encoded state shape ({self.state_dim},), "
                f"got {encoded.shape}."
            )

        if not np.all(np.isfinite(encoded)):
            raise ValueError("Encoded state contains non-finite values.")

        return encoded

    # ---------------------------------------------------------
    # Action selection
    # ---------------------------------------------------------

    def select_action(
        self,
        state,
        valid_actions: Sequence[Action],
        explore: bool = True,
    ) -> Action:
        """
        Select an Action from the environment's valid action list.

        During exploration:
            Randomly select a valid action with probability epsilon.

        During exploitation:
            Select the valid action with the highest Q-value.
        """

        if not valid_actions:
            raise ValueError("Cannot select an action from an empty list.")

        valid_indices = self.action_encoder.encode_valid_actions(
            valid_actions
        )

        if explore and self.random.random() < self.epsilon:
            return self.random.choice(list(valid_actions))

        encoded_state = self._encode_state(state)

        state_tensor = torch.as_tensor(
            encoded_state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        self.online_network.eval()

        with torch.no_grad():
            q_values = self.online_network(state_tensor).squeeze(0)

            valid_index_tensor = torch.as_tensor(
                valid_indices,
                dtype=torch.long,
                device=self.device,
            )

            valid_q_values = q_values[valid_index_tensor]

            best_position = torch.argmax(valid_q_values).item()

            best_action_index = int(valid_indices[best_position])

        self.online_network.train()

        return self.action_encoder.decode(best_action_index)

    # ---------------------------------------------------------
    # Experience storage
    # ---------------------------------------------------------

    def remember(
        self,
        state,
        action: Action,
        reward: float,
        next_state,
        done: bool,
        next_valid_actions: Sequence[Action],
    ) -> None:
        """Store one environment transition in replay memory."""

        encoded_state = self._encode_state(state)

        action_index = self.action_encoder.encode(action)

        if done:
            encoded_next_state = None
            next_action_indices = []

        else:
            if next_state is None:
                raise ValueError(
                    "A non-terminal transition must have a next state."
                )

            encoded_next_state = self._encode_state(next_state)

            if not next_valid_actions:
                raise ValueError(
                    "A non-terminal transition must have valid next actions."
                )

            next_action_indices = (
                self.action_encoder.encode_valid_actions(
                    next_valid_actions
                ).tolist()
            )

        self.replay_buffer.add(
            state=encoded_state,
            action=action_index,
            reward=reward,
            next_state=encoded_next_state,
            done=done,
            next_valid_actions=next_action_indices,
        )

        self.total_steps += 1

    # ---------------------------------------------------------
    # Learning
    # ---------------------------------------------------------

    def train_step(self) -> Optional[float]:
        """
        Perform one DQN gradient update.

        Returns:
            Training loss, or None if training cannot happen yet.
        """

        # Wait until sufficient experiences are available.
        if len(self.replay_buffer) < self.config.learning_starts:
            return None

        # Respect configured training frequency.
        if self.total_steps % self.config.train_frequency != 0:
            return None

        # Sample random experiences.
        batch = self.replay_buffer.sample(
            self.config.batch_size
        )

        states = torch.as_tensor(
            np.stack([exp.state for exp in batch]),
            dtype=torch.float32,
            device=self.device,
        )

        actions = torch.as_tensor(
            [exp.action for exp in batch],
            dtype=torch.long,
            device=self.device,
        )

        rewards = torch.as_tensor(
            [exp.reward for exp in batch],
            dtype=torch.float32,
            device=self.device,
        )

        dones = torch.as_tensor(
            [exp.done for exp in batch],
            dtype=torch.float32,
            device=self.device,
        )

        # Q_online(s, a)
        current_q_values = self.online_network(states).gather(
            1,
            actions.unsqueeze(1),
        ).squeeze(1)

        # Calculate target values.
        # Terminal experiences do not require a next-state Q-value.
        target_values = rewards.clone()

        with torch.no_grad():

            for i, experience in enumerate(batch):

                if experience.done:
                    continue

                next_state_tensor = torch.as_tensor(
                    experience.next_state,
                    dtype=torch.float32,
                    device=self.device,
                ).unsqueeze(0)

                valid_indices = torch.as_tensor(
                    experience.next_valid_actions,
                    dtype=torch.long,
                    device=self.device,
                )

                next_q_values = self.target_network(
                    next_state_tensor
                ).squeeze(0)

                # Only consider valid next actions.
                max_next_q = next_q_values[valid_indices].max()

                target_values[i] += (
                    self.config.gamma
                    * (1.0 - dones[i])
                    * max_next_q
                )

        # Huber loss.
        loss = F.smooth_l1_loss(
            current_q_values,
            target_values,
        )

        # Backpropagation.
        self.optimizer.zero_grad()

        loss.backward()

        # Gradient clipping.
        nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            self.config.max_gradient_norm,
        )

        self.optimizer.step()

        self.gradient_steps += 1

        # Synchronize target network periodically.
        if (
            self.total_steps % self.config.target_update_interval == 0
        ):
            self.update_target_network()

        return float(loss.item())

    # ---------------------------------------------------------
    # Target network
    # ---------------------------------------------------------

    def update_target_network(self) -> None:
        """Copy online-network weights into the target network."""

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

        self.target_network.eval()
