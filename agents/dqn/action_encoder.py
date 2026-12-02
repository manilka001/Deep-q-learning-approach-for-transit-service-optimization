
"""
Convert environment Action objects to fixed DQN output indexes.

The DQN always produces 50 Q-values for the current configuration:
15 stops and 8 maximum routes.
"""

from typing import Sequence

import numpy as np

from transit_rl.environment.actions import (
    Action,
    ADD_STOP,
    REMOVE_LAST_STOP,
    END_ROUTE,
    INCREASE_FREQUENCY,
    DECREASE_FREQUENCY,
    KEEP_ROUTE,
    REMOVE_ROUTE,
    FINISH_PLAN,
)


class ActionEncoder:
    def __init__(self, num_stops: int, max_routes: int):
        if num_stops <= 0:
            raise ValueError("num_stops must be positive.")

        if max_routes <= 0:
            raise ValueError("max_routes must be positive.")

        self.num_stops = num_stops
        self.max_routes = max_routes

        # Build one fixed list of every possible action.
        self.index_to_action = (
            [Action(ADD_STOP, stop) for stop in range(1, num_stops + 1)]
            + [
                Action(REMOVE_LAST_STOP),
                Action(END_ROUTE),
            ]
            + [
                Action(INCREASE_FREQUENCY, route_idx)
                for route_idx in range(max_routes)
            ]
            + [
                Action(DECREASE_FREQUENCY, route_idx)
                for route_idx in range(max_routes)
            ]
            + [
                Action(KEEP_ROUTE, route_idx)
                for route_idx in range(max_routes)
            ]
            + [
                Action(REMOVE_ROUTE, route_idx)
                for route_idx in range(max_routes)
            ]
            + [Action(FINISH_PLAN)]
        )

        # Reverse mapping: Action -> integer index.
        self.action_to_index = {
            action: index
            for index, action in enumerate(self.index_to_action)
        }

        self.num_actions = len(self.index_to_action)

    def encode(self, action: Action) -> int:
        """Convert an Action object into its DQN output index."""
        try:
            return self.action_to_index[action]
        except KeyError:
            raise ValueError(f"Unknown or unsupported action: {action}")

    def decode(self, index: int) -> Action:
        """Convert a DQN output index back into an Action object."""
        if not isinstance(index, (int, np.integer)):
            raise TypeError("Action index must be an integer.")

        if index < 0 or index >= self.num_actions:
            raise ValueError(f"Invalid action index: {index}")

        return self.index_to_action[index]

    def encode_valid_actions(
        self,
        valid_actions: Sequence[Action],
    ) -> np.ndarray:
        """Convert the environment's valid actions into DQN indexes."""
        return np.asarray(
            [self.encode(action) for action in valid_actions],
            dtype=np.int64,
        )
