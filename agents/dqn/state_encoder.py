
from __future__ import annotations

from typing import Sequence

import numpy as np

from transit_rl.environment.state import EnvironmentState
from transit_rl.environment.service_plan import RouteService


class StateEncoder:
    """
    Converts EnvironmentState into a fixed-size numerical vector
    suitable for a Deep Q-Network.

    Existing environment state and service-plan structures
    remain unchanged.
    """

    def __init__(
        self,
        num_stops: int,
        max_route_length: int,
        max_routes: int,
        num_hours: int,
        max_fleet: int,
        min_frequency: float,
        max_frequency: float,
        od_scale: float,
    ) -> None:

        self.num_stops = num_stops
        self.max_route_length = max_route_length
        self.max_routes = max_routes
        self.num_hours = num_hours
        self.max_fleet = max_fleet

        self.min_frequency = min_frequency
        self.max_frequency = max_frequency

        if od_scale <= 0:
            raise ValueError("od_scale must be positive.")

        self.od_scale = float(od_scale)

        self.input_dim = self._calculate_input_dim()

    # --------------------------------------------------
    # Calculate input dimension
    # --------------------------------------------------

    def _calculate_input_dim(self) -> int:

        hour_dim = 1

        od_dim = self.num_stops ** 2

        route_dim = (
            self.max_route_length * self.num_stops
        )

        current_plan_route_dim = route_dim + 2

        current_plan_dim = (
            self.max_routes * current_plan_route_dim
        )

        previous_plan_route_dim = route_dim + 1

        previous_plan_dim = (
            self.max_routes * previous_plan_route_dim
        )

        fleet_dim = 1

        return (
            hour_dim
            + od_dim
            + route_dim
            + current_plan_dim
            + previous_plan_dim
            + fleet_dim
        )

    # --------------------------------------------------
    # Encode a single route
    # --------------------------------------------------

    def _encode_route(
        self,
        route: Sequence[int],
    ) -> np.ndarray:

        if len(route) > self.max_route_length:
            raise ValueError(
                "Route exceeds MAX_ROUTE_LENGTH."
            )

        encoded = np.zeros(
            (self.max_route_length, self.num_stops),
            dtype=np.float32,
        )

        for position, stop_id in enumerate(route):

            if not 1 <= stop_id <= self.num_stops:
                raise ValueError(
                    f"Invalid stop ID: {stop_id}"
                )

            encoded[position, stop_id - 1] = 1.0

        return encoded.flatten()

    # --------------------------------------------------
    # Encode OD matrix
    # --------------------------------------------------

    def _encode_od_matrix(
        self,
        od_matrix: Sequence[Sequence[float]],
    ) -> np.ndarray:

        matrix = np.asarray(
            od_matrix,
            dtype=np.float32,
        )

        expected_shape = (
            self.num_stops,
            self.num_stops,
        )

        if matrix.shape != expected_shape:
            raise ValueError(
                f"Expected OD matrix shape {expected_shape}, "
                f"received {matrix.shape}."
            )

        if not np.all(np.isfinite(matrix)):
            raise ValueError(
                "OD matrix contains non-finite values."
            )

        if np.any(matrix < 0):
            raise ValueError(
                "OD matrix contains negative demand."
            )

        # Logarithmic normalization.
        normalized = (
            np.log1p(matrix)
            / np.log1p(self.od_scale)
        )

        # All matrices should use the same global scale.
        if np.any(normalized > 1.000001):
            raise ValueError(
                "OD value exceeds the configured global od_scale."
            )

        return normalized.flatten().astype(np.float32)

    # --------------------------------------------------
    # Encode frequency
    # --------------------------------------------------

    def _encode_frequency(
        self,
        frequency: float,
    ) -> float:

        if not (
            self.min_frequency
            <= frequency
            <= self.max_frequency
        ):
            raise ValueError(
                f"Invalid frequency: {frequency}"
            )

        frequency_range = (
            self.max_frequency - self.min_frequency
        )

        if frequency_range == 0:
            return 0.0

        return (
            frequency - self.min_frequency
        ) / frequency_range

    # --------------------------------------------------
    # Encode current service plan
    # --------------------------------------------------

    def _encode_current_plan(
        self,
        plan: Sequence[RouteService],
    ) -> np.ndarray:

        if len(plan) > self.max_routes:
            raise ValueError(
                "Current plan exceeds MAX_ROUTES."
            )

        features = []

        for route_service in plan:

            route_features = self._encode_route(
                route_service.route
            )

            frequency_feature = self._encode_frequency(
                route_service.frequency
            )

            kept_feature = float(
                route_service.kept
            )

            features.extend(route_features)

            features.append(frequency_feature)
            features.append(kept_feature)

        route_feature_dim = (
            self.max_route_length * self.num_stops + 2
        )

        missing_routes = (
            self.max_routes - len(plan)
        )

        features.extend(
            [0.0] * route_feature_dim * missing_routes
        )

        return np.asarray(features, dtype=np.float32)

    # --------------------------------------------------
    # Encode previous service plan
    # --------------------------------------------------

    def _encode_previous_plan(
        self,
        plan: Sequence[RouteService],
    ) -> np.ndarray:

        if len(plan) > self.max_routes:
            raise ValueError(
                "Previous plan exceeds MAX_ROUTES."
            )

        features = []

        for route_service in plan:

            route_features = self._encode_route(
                route_service.route
            )

            frequency_feature = self._encode_frequency(
                route_service.frequency
            )

            features.extend(route_features)
            features.append(frequency_feature)

        route_feature_dim = (
            self.max_route_length * self.num_stops + 1
        )

        missing_routes = (
            self.max_routes - len(plan)
        )

        features.extend(
            [0.0] * route_feature_dim * missing_routes
        )

        return np.asarray(features, dtype=np.float32)

    # --------------------------------------------------
    # Encode complete environment state
    # --------------------------------------------------

    def encode(
        self,
        state: EnvironmentState,
    ) -> np.ndarray:

        # 1. Hour
        if not 1 <= state.hour <= self.num_hours:
            raise ValueError(
                f"Invalid hour: {state.hour}. "
                f"Expected 1 to {self.num_hours}."
            )

        hour_feature = np.asarray(
            [
                (state.hour - 1)
                / max(self.num_hours - 1, 1)
            ],
            dtype=np.float32,
        )

        # 2. OD matrix
        od_features = self._encode_od_matrix(
            state.od_matrix
        )

        # 3. Route currently under construction
        current_route_features = self._encode_route(
            state.current_route
        )

        # 4. Current service plan
        current_plan_features = (
            self._encode_current_plan(
                state.current_plan
            )
        )

        # 5. Previous service plan
        previous_plan_features = (
            self._encode_previous_plan(
                state.previous_plan
            )
        )

        # 6. Remaining fleet
        if not 0 <= state.fleet_remaining <= self.max_fleet:
            raise ValueError(
                "Invalid remaining fleet."
            )

        fleet_feature = np.asarray(
            [
                state.fleet_remaining / self.max_fleet
            ],
            dtype=np.float32,
        )

        # Combine all features.
        encoded_state = np.concatenate([
            hour_feature,
            od_features,
            current_route_features,
            current_plan_features,
            previous_plan_features,
            fleet_feature,
        ])

        # Validate output.
        if encoded_state.shape != (self.input_dim,):
            raise ValueError(
                f"Expected {self.input_dim} features, "
                f"received {len(encoded_state)}."
            )

        if not np.all(np.isfinite(encoded_state)):
            raise ValueError(
                "Encoded state contains non-finite values."
            )

        return encoded_state.astype(np.float32)
