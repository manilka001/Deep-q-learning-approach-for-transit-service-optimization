
"""
DQN neural network.

Input:
    Encoded environment state (2,291 features).

Output:
    Q-values for all possible actions (50 outputs).
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim_1: int = 512,
        hidden_dim_2: int = 256,
    ):
        super().__init__()

        if state_dim <= 0:
            raise ValueError("state_dim must be positive.")

        if action_dim <= 0:
            raise ValueError("action_dim must be positive.")

        if hidden_dim_1 <= 0 or hidden_dim_2 <= 0:
            raise ValueError("Hidden dimensions must be positive.")

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim_1),
            nn.ReLU(),

            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),

            nn.Linear(hidden_dim_2, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Calculate Q-values for the given state.

        Expected input:
            (batch_size, state_dim)

        Output:
            (batch_size, action_dim)
        """
        if state.dim() != 2:
            raise ValueError(
                f"Expected a 2D tensor (batch_size, state_dim), "
                f"got shape {tuple(state.shape)}"
            )

        if state.shape[1] != self.network[0].in_features:
            raise ValueError(
                f"Expected {self.network[0].in_features} input features, "
                f"got {state.shape[1]}"
            )

        return self.network(state)
