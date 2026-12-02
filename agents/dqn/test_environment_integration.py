
"""Integration test: DQN agent interacting with the real transit environment."""

import numpy as np

from transit_rl.config import ExperimentConfig
from transit_rl.data.od_loader import load_od_matrices
from transit_rl.data.network import load_network_from_csv

from transit_rl.environment.transit_environment import TransitEnvironment

from transit_rl.agents.dqn.agent import DQNAgent
from transit_rl.agents.dqn.config import DQNConfig
from transit_rl.agents.dqn.state_encoder import StateEncoder
from transit_rl.agents.dqn.action_encoder import ActionEncoder


def run_integration_test():

    print("\nDQN ENVIRONMENT INTEGRATION TEST")
    print("=" * 50)

    # --------------------------------------------------
    # 1. Load the existing experiment configuration
    # --------------------------------------------------

    cfg = ExperimentConfig()
    cfg.validate()

    print(f"Configured hours: {cfg.num_hours}")
    print(f"Maximum fleet: {cfg.max_fleet}")

    # --------------------------------------------------
    # 2. Load the actual transit network
    # --------------------------------------------------

    network = load_network_from_csv(
        cfg.links_path,
        cfg.num_stops,
        cfg.links_are_bidirectional,
        cfg.input_stop_id_base,
    )

    print("PASS: Transit network loaded.")

    # --------------------------------------------------
    # 3. Load the actual OD matrices
    # --------------------------------------------------

    od_matrices = load_od_matrices(
        cfg.od_dir,
        cfg.od_filename_pattern,
        cfg.num_hours,
        cfg.num_stops,
        cfg.od_file_numbers(),
    )

    print(f"PASS: Loaded {len(od_matrices)} OD matrices.")

    # Use one global scale for every state.
    od_scale = max(
        float(np.max(matrix))
        for matrix in od_matrices
    )

    if od_scale <= 0:
        raise ValueError("OD scale must be positive.")

    print(f"Global OD scale: {od_scale}")

    # --------------------------------------------------
    # 4. Create the real transit environment
    # --------------------------------------------------

    env = TransitEnvironment(
        network=network,
        od_matrices=od_matrices,
        cfg=cfg,
    )

    state = env.reset()

    print("PASS: Transit environment initialized.")

    # --------------------------------------------------
    # 5. Create the actual state encoder
    # --------------------------------------------------

    state_encoder = StateEncoder(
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
    # 6. Create the action encoder
    # --------------------------------------------------

    action_encoder = ActionEncoder(
        num_stops=cfg.num_stops,
        max_routes=cfg.max_routes,
    )

    # --------------------------------------------------
    # 7. Create the DQN agent
    # --------------------------------------------------

    dqn_config = DQNConfig(
        seed=2024,
    )

    agent = DQNAgent(
        state_dim=state_encoder.input_dim,
        state_encoder=state_encoder,
        action_encoder=action_encoder,
        config=dqn_config,
    )

    print("PASS: DQN agent initialized.")
    print(f"State dimension: {state_encoder.input_dim}")
    print(f"Number of possible actions: {action_encoder.num_actions}")
    print(f"Device: {agent.device}")

    # --------------------------------------------------
    # 8. Run one complete episode
    # --------------------------------------------------

    total_reward = 0.0
    total_steps = 0

    max_allowed_steps = (
        cfg.num_hours * cfg.max_steps_per_hour
    )

    done = False

    while not done:

        # Get actions allowed by the real environment.
        valid_actions = env.valid_actions()

        if not valid_actions:
            raise RuntimeError(
                "Environment returned no valid actions "
                "before episode termination."
            )

        # Select an action using the DQN agent.
        action = agent.select_action(
            state=state,
            valid_actions=valid_actions,
            explore=True,
        )

        # Safety check: selected action must be valid.
        if action not in valid_actions:
            raise AssertionError(
                f"Agent selected invalid action: {action}"
            )

        # Execute the action in the real environment.
        result = env.step(action)

        total_reward += result.reward
        total_steps += 1

        # Get valid actions for the next state.
        if result.done:
            next_valid_actions = []
        else:
            next_valid_actions = env.valid_actions()

        # Store the transition in experience replay.
        agent.remember(
            state=state,
            action=action,
            reward=result.reward,
            next_state=result.next_state,
            done=result.done,
            next_valid_actions=next_valid_actions,
        )

        # Move to the next state.
        state = result.next_state
        done = result.done

        # Safety limit to prevent an unexpected infinite loop.
        if total_steps > max_allowed_steps:
            raise RuntimeError(
                "Episode exceeded the configured maximum "
                "number of environment steps."
            )

        if total_steps % 50 == 0:
            print(
                f"Steps: {total_steps} | "
                f"Reward: {total_reward:.4f}"
            )

    # --------------------------------------------------
    # 9. Validate episode completion
    # --------------------------------------------------

    assert done
    assert total_steps > 0
    assert len(agent.replay_buffer) == total_steps
    assert agent.total_steps == total_steps

    print("\nINTEGRATION TEST RESULTS")
    print("-" * 50)
    print(f"Completed hours: {cfg.num_hours}")
    print(f"Total environment steps: {total_steps}")
    print(f"Total episode reward: {total_reward:.6f}")
    print(f"Stored experiences: {len(agent.replay_buffer)}")

    print("-" * 50)
    print("PASS: Episode completed successfully.")
    print("PASS: All selected actions were valid.")
    print("PASS: All transitions were stored.")
    print("PASS: Terminal transition handled correctly.")

    print("=" * 50)
    print("DQN ENVIRONMENT INTEGRATION TEST PASSED")


if __name__ == "__main__":
    run_integration_test()
