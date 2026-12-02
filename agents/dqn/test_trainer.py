
"""Small-scale training test for the DQN trainer."""

import numpy as np

from transit_rl.config import ExperimentConfig
from transit_rl.data.od_loader import load_od_matrices
from transit_rl.data.network import load_network_from_csv

from transit_rl.environment.transit_environment import TransitEnvironment

from transit_rl.agents.dqn.agent import DQNAgent
from transit_rl.agents.dqn.config import DQNConfig
from transit_rl.agents.dqn.state_encoder import StateEncoder
from transit_rl.agents.dqn.action_encoder import ActionEncoder
from transit_rl.agents.dqn.trainer import DQNTrainer


def run_trainer_test():

    print("\nDQN TRAINER TEST")
    print("=" * 50)

    # 1. Load experiment configuration.
    cfg = ExperimentConfig()
    cfg.validate()

    print(f"Configured hours: {cfg.num_hours}")

    # 2. Load network.
    network = load_network_from_csv(
        cfg.links_path,
        cfg.num_stops,
        cfg.links_are_bidirectional,
        cfg.input_stop_id_base,
    )

    # 3. Load OD matrices.
    od_matrices = load_od_matrices(
        cfg.od_dir,
        cfg.od_filename_pattern,
        cfg.num_hours,
        cfg.num_stops,
        cfg.od_file_numbers(),
    )

    od_scale = max(
        float(np.max(matrix))
        for matrix in od_matrices
    )

    print(f"Loaded OD matrices: {len(od_matrices)}")
    print(f"OD scale: {od_scale}")

    # 4. Create environment.
    env = TransitEnvironment(
        network=network,
        od_matrices=od_matrices,
        cfg=cfg,
    )

    # 5. Create state encoder.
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

    # 6. Create action encoder.
    action_encoder = ActionEncoder(
        num_stops=cfg.num_stops,
        max_routes=cfg.max_routes,
    )

    # 7. Use temporary settings for this test.
    test_config = DQNConfig(
        hidden_dim_1=64,
        hidden_dim_2=32,
        learning_rate=0.0001,
        gamma=1.0,
        replay_buffer_capacity=1000,
        batch_size=4,
        learning_starts=4,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=1000,
        target_update_interval=10,
        train_frequency=1,
        seed=2024,
    )

    # 8. Create DQN agent.
    agent = DQNAgent(
        state_dim=state_encoder.input_dim,
        state_encoder=state_encoder,
        action_encoder=action_encoder,
        config=test_config,
    )

    # 9. Create trainer.
    trainer = DQNTrainer(
        env=env,
        agent=agent,
        num_episodes=5,
    )

    # 10. Train.
    results = trainer.train()

    # 11. Validate results.
    assert len(results["episode_rewards"]) == 5
    assert len(results["episode_steps"]) == 5
    assert len(results["episode_losses"]) == 5

    assert all(
        np.isfinite(reward)
        for reward in results["episode_rewards"]
    )

    assert all(
        steps > 0
        for steps in results["episode_steps"]
    )

    assert agent.gradient_steps > 0

    print("\nTRAINER TEST RESULTS")
    print("-" * 50)

    print(f"Completed episodes: {len(results['episode_rewards'])}")
    print(f"Total environment steps: {agent.total_steps}")
    print(f"Gradient updates: {agent.gradient_steps}")
    print(f"Replay buffer size: {len(agent.replay_buffer)}")

    print("-" * 50)
    print("PASS: All episodes completed.")
    print("PASS: Experiences were stored.")
    print("PASS: Neural network training occurred.")
    print("PASS: Training statistics were recorded.")

    print("=" * 50)
    print("DQN TRAINER TEST PASSED")


if __name__ == "__main__":
    run_trainer_test()
