
"""
DQN-specific hyperparameters.

These settings control neural-network training.
Transit environment settings remain in transit_rl/config.py.
"""

from dataclasses import dataclass


@dataclass
class DQNConfig:

    # Neural network
    hidden_dim_1: int = 512
    hidden_dim_2: int = 256

    # Optimizer
    learning_rate: float = 0.0001

    # Discount factor
    # Keep this consistent with the existing environment configuration.
    gamma: float = 1.0

    # Experience replay
    replay_buffer_capacity: int = 100_000
    batch_size: int = 128
    learning_starts: int = 5_000

    # Epsilon-greedy exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 1_000_000

    # Target network
    target_update_interval: int = 10_000

    # Training
    train_frequency: int = 1
    max_gradient_norm: float = 10.0

    # Reproducibility
    seed: int = 2024

    def validate(self) -> None:
        """Validate DQN hyperparameters."""

        if self.hidden_dim_1 <= 0 or self.hidden_dim_2 <= 0:
            raise ValueError("Hidden dimensions must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("Gamma must be between 0 and 1.")

        if self.replay_buffer_capacity <= 0:
            raise ValueError("Replay buffer capacity must be positive.")

        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if self.learning_starts < self.batch_size:
            raise ValueError(
                "learning_starts must be at least batch_size."
            )

        if not 0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0:
            raise ValueError("Invalid epsilon values.")

        if self.epsilon_decay_steps <= 0:
            raise ValueError("epsilon_decay_steps must be positive.")

        if self.target_update_interval <= 0:
            raise ValueError("Target update interval must be positive.")

        if self.train_frequency <= 0:
            raise ValueError("Train frequency must be positive.")

        if self.max_gradient_norm <= 0:
            raise ValueError("Maximum gradient norm must be positive.")
