
"""
Experience replay buffer for DQN.

Stores transitions:
    state
    action
    reward
    next_state
    done
    next_valid_actions

The next_valid_actions field is required because the transit
environment uses dynamic action masking.
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence
import random

import numpy as np


@dataclass(frozen=True)
class Experience:
    state: np.ndarray
    action: int
    reward: float
    next_state: Optional[np.ndarray]
    done: bool
    next_valid_actions: tuple[int, ...]


class ReplayBuffer:
    def __init__(self, capacity: int, seed: Optional[int] = None):
        if capacity <= 0:
            raise ValueError("Buffer capacity must be positive.")

        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.random = random.Random(seed)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: Optional[np.ndarray],
        done: bool,
        next_valid_actions: Sequence[int],
    ) -> None:
        """Store one environment transition."""

        state = np.asarray(state, dtype=np.float32).copy()

        if state.ndim != 1:
            raise ValueError("state must be a one-dimensional array.")

        if not np.all(np.isfinite(state)):
            raise ValueError("state contains non-finite values.")

        if not isinstance(action, (int, np.integer)):
            raise TypeError("action must be an integer index.")

        if not np.isfinite(reward):
            raise ValueError("reward must be finite.")

        if not isinstance(done, (bool, np.bool_)):
            raise TypeError("done must be a boolean.")

        if done:
            if next_state is not None:
                raise ValueError("Terminal transitions must have next_state=None.")

            if next_valid_actions:
                raise ValueError(
                    "Terminal transitions must not have next valid actions."
                )

            stored_next_state = None
            stored_next_actions = ()

        else:
            if next_state is None:
                raise ValueError("Non-terminal transitions need a next_state.")

            stored_next_state = np.asarray(
                next_state, dtype=np.float32
            ).copy()

            if stored_next_state.ndim != 1:
                raise ValueError("next_state must be a one-dimensional array.")

            if stored_next_state.shape != state.shape:
                raise ValueError(
                    "state and next_state must have the same dimensions."
                )

            if not np.all(np.isfinite(stored_next_state)):
                raise ValueError("next_state contains non-finite values.")

            if not next_valid_actions:
                raise ValueError(
                    "Non-terminal transitions need at least one valid next action."
                )

            if any(
                not isinstance(index, (int, np.integer))
                for index in next_valid_actions
            ):
                raise TypeError("next_valid_actions must contain integer indexes.")

            if any(index < 0 for index in next_valid_actions):
                raise ValueError("Action indexes cannot be negative.")

            stored_next_actions = tuple(
                int(index) for index in next_valid_actions
            )

        self.buffer.append(
            Experience(
                state=state,
                action=int(action),
                reward=float(reward),
                next_state=stored_next_state,
                done=bool(done),
                next_valid_actions=stored_next_actions,
            )
        )

    def sample(self, batch_size: int) -> list[Experience]:
        """Randomly sample a batch of experiences."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if batch_size > len(self.buffer):
            raise ValueError(
                f"Cannot sample {batch_size} experiences "
                f"from a buffer containing {len(self.buffer)}."
            )

        return self.random.sample(list(self.buffer), batch_size)

    def __len__(self) -> int:
        return len(self.buffer)

    def is_ready(self, batch_size: int) -> bool:
        """Check whether enough experiences exist for a training batch."""
        return len(self.buffer) >= batch_size
