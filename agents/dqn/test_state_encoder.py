
from __future__ import annotations

import numpy as np

from transit_rl.config import ExperimentConfig
from transit_rl.data.network import load_network_from_csv
from transit_rl.data.od_loader import load_od_matrices
from transit_rl.environment.transit_environment import TransitEnvironment
from transit_rl.agents.dqn.state_encoder import StateEncoder


def main() -> None:
    # --------------------------------------------------
    # 1. Load the existing experiment configuration
    # --------------------------------------------------
    cfg = ExperimentConfig()
    cfg.validate()

    print("Configuration loaded.")
    print(f"Number of hours: {cfg.num_hours}")

    # --------------------------------------------------
    # 2. Load the original Mandl network
    # --------------------------------------------------
    network = load_network_from_csv(
        cfg.links_path,
        cfg.num_stops,
        cfg.links_are_bidirectional,
        cfg.input_stop_id_base,
    )

    print(f"Network loaded: {network.num_stops} stops")

    # --------------------------------------------------
    # 3. Load all OD matrices in episode order
    # --------------------------------------------------
    od_matrices = load_od_matrices(
        cfg.od_dir,
        cfg.od_filename_pattern,
        cfg.num_hours,
        cfg.num_stops,
        cfg.od_file_numbers(),
    )

    print(f"OD matrices loaded: {len(od_matrices)}")

    # Calculate the largest individual OD cell value
    # across all loaded matrices.
    od_scale = max(float(matrix.max()) for matrix in od_matrices)

    if od_scale <= 0:
        raise ValueError("OD scale must be greater than zero.")

    print(f"Global OD scale: {od_scale}")

    # --------------------------------------------------
    # 4. Create the existing transit environment
    # --------------------------------------------------
    env = TransitEnvironment(
        network=network,
        od_matrices=od_matrices,
        cfg=cfg,
    )

    # Reset environment and retrieve initial state
    state = env.reset()

    print(f"Initial environment hour: {state.hour}")

    # --------------------------------------------------
    # 5. Create the DQN state encoder
    # --------------------------------------------------
    encoder = StateEncoder(
        num_stops=cfg.num_stops,
        max_route_length=cfg.max_route_length,
        max_routes=cfg.max_routes,
        num_hours=cfg.num_hours,
        max_fleet=cfg.max_fleet,
        min_frequency=cfg.min_frequency,
        max_frequency=cfg.max_frequency,
        od_scale=od_scale,
    )

    # --------------------------------------------------
    # 6. Encode the initial state
    # --------------------------------------------------
    encoded_state = encoder.encode(state)

    # --------------------------------------------------
    # 7. Validate the encoded output
    # --------------------------------------------------
    assert encoded_state.shape == (encoder.input_dim,)
    assert encoded_state.dtype == np.float32
    assert np.all(np.isfinite(encoded_state))
    assert np.all(encoded_state >= 0.0)
    assert np.all(encoded_state <= 1.000001)

    print("\nSTATE ENCODER TEST PASSED")
    print("-------------------------")
    print(f"Input dimension: {encoder.input_dim}")
    print(f"Output shape: {encoded_state.shape}")
    print(f"Data type: {encoded_state.dtype}")
    print(f"Minimum feature: {encoded_state.min():.6f}")
    print(f"Maximum feature: {encoded_state.max():.6f}")
    print(f"Valid actions at initial state: {len(env.valid_actions())}")


if __name__ == "__main__":
    main()
