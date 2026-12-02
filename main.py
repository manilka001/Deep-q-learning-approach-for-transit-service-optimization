"""
Main entry point for DQN transit network and frequency optimization.

Runs the configured number of independent replications and saves:
- Episode-level training statistics
- A DQN checkpoint for each replication
- A summary of all replications
"""

import csv
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from transit_rl.config import ExperimentConfig
from transit_rl.data.network import load_network_from_csv
from transit_rl.data.od_loader import load_od_matrices
from transit_rl.environment.transit_environment import TransitEnvironment

from transit_rl.agents.dqn.config import DQNConfig
from transit_rl.agents.dqn.state_encoder import StateEncoder
from transit_rl.agents.dqn.action_encoder import ActionEncoder
from transit_rl.agents.dqn.agent import DQNAgent
from transit_rl.agents.dqn.trainer import DQNTrainer


def set_random_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_episode_results(
    output_path: Path,
    results: Dict[str, List[float]],
) -> None:
    """Save episode-level statistics to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)

        writer.writerow(
            [
                "episode",
                "episode_reward",
                "episode_steps",
                "mean_loss",
            ]
        )

        for index, reward in enumerate(results["episode_rewards"]):
            writer.writerow(
                [
                    index + 1,
                    reward,
                    results["episode_steps"][index],
                    results["episode_losses"][index],
                ]
            )


def save_checkpoint(
    output_path: Path,
    agent: DQNAgent,
    replication: int,
    seed: int,
    cfg: ExperimentConfig,
    od_scale: float,
) -> None:
    """Save the trained networks and relevant run information."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "replication": replication,
        "seed": seed,
        "online_network_state_dict": agent.online_network.state_dict(),
        "target_network_state_dict": agent.target_network.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "total_steps": agent.total_steps,
        "gradient_steps": agent.gradient_steps,
        "od_scale": od_scale,
        "num_hours": cfg.num_hours,
        "num_stops": cfg.num_stops,
    }

    torch.save(checkpoint, output_path)


def main() -> None:
    """Load the experiment and run all DQN replications."""

    # ---------------------------------------------------------
    # 1. Load and validate the experiment configuration.
    # ---------------------------------------------------------
    cfg = ExperimentConfig()
    cfg.validate()

    output_dir = Path(cfg.results_dir) / "dqn"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("DQN TRANSIT OPTIMIZATION")
    print("=" * 60)
    print(f"Configured hours: {cfg.num_hours}")
    print(f"Episodes per replication: {cfg.num_episodes}")
    print(f"Number of replications: {cfg.num_replications}")
    print(f"Output directory: {output_dir.resolve()}")

    # ---------------------------------------------------------
    # 2. Load the network and OD matrices once.
    # ---------------------------------------------------------
    print("\nLoading transit network...")

    network = load_network_from_csv(
        cfg.links_path,
        cfg.num_stops,
        cfg.links_are_bidirectional,
        cfg.input_stop_id_base,
    )

    print("Transit network loaded.")

    print("\nLoading OD matrices...")

    od_matrices = load_od_matrices(
        cfg.od_dir,
        cfg.od_filename_pattern,
        cfg.num_hours,
        cfg.num_stops,
        cfg.od_file_numbers(),
    )

    print(f"Loaded {len(od_matrices)} OD matrices.")

    # Used only to normalize OD values in the neural-network input.
    # The matrices passed to the environment remain unchanged.
    od_scale = max(float(np.max(matrix)) for matrix in od_matrices)

    print(f"Global OD scale: {od_scale}")

    # ---------------------------------------------------------
    # 3. Select the training device.
    # ---------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nTraining device: {device}")

    replication_summaries = []

    # ---------------------------------------------------------
    # 4. Run each independent replication.
    # ---------------------------------------------------------
    for replication in range(1, cfg.num_replications + 1):

        seed = cfg.seed_for_replication(replication)
        set_random_seeds(seed)

        print("\n" + "=" * 60)
        print(f"REPLICATION {replication}/{cfg.num_replications}")
        print(f"Random seed: {seed}")
        print("=" * 60)

        # Each replication starts with a fresh environment.
        env = TransitEnvironment(
            network=network,
            od_matrices=od_matrices,
            cfg=cfg,
        )

        # Encode the environment state for the DQN.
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

        # Convert environment actions to fixed DQN action indexes.
        action_encoder = ActionEncoder(
            num_stops=cfg.num_stops,
            max_routes=cfg.max_routes,
        )

        # Use the replication seed for the DQN agent as well.
        dqn_config = DQNConfig(seed=seed)

        agent = DQNAgent(
            state_dim=state_encoder.input_dim,
            state_encoder=state_encoder,
            action_encoder=action_encoder,
            config=dqn_config,
            device=device,
        )

        trainer = DQNTrainer(
            env=env,
            agent=agent,
            num_episodes=cfg.num_episodes,
        )

        # Train the agent.
        results = trainer.train()

        # -----------------------------------------------------
        # 5. Save this replication's results and checkpoint.
        # -----------------------------------------------------
        episode_csv = output_dir / f"replication_{replication}_episodes.csv"
        checkpoint_path = output_dir / f"replication_{replication}_checkpoint.pt"

        save_episode_results(episode_csv, results)

        save_checkpoint(
            output_path=checkpoint_path,
            agent=agent,
            replication=replication,
            seed=seed,
            cfg=cfg,
            od_scale=od_scale,
        )

        rewards = results["episode_rewards"]

        summary = {
            "replication": replication,
            "seed": seed,
            "episodes_completed": len(rewards),
            "mean_episode_reward": float(np.mean(rewards)),
            "best_episode_reward": float(np.max(rewards)),
            "last_100_episode_mean_reward": float(
                np.mean(rewards[-100:])
            ),
            "total_environment_steps": int(sum(results["episode_steps"])),
            "total_gradient_steps": int(agent.gradient_steps),
            "episode_results_file": episode_csv.name,
            "checkpoint_file": checkpoint_path.name,
        }

        replication_summaries.append(summary)

        print("\nReplication summary")
        print("-" * 40)
        print(f"Mean episode reward: {summary['mean_episode_reward']:.4f}")
        print(f"Best episode reward: {summary['best_episode_reward']:.4f}")
        print(
            "Last 100 episode mean reward: "
            f"{summary['last_100_episode_mean_reward']:.4f}"
        )
        print(f"Results saved to: {episode_csv}")
        print(f"Checkpoint saved to: {checkpoint_path}")

    # ---------------------------------------------------------
    # 6. Save the combined replication summary.
    # ---------------------------------------------------------
    summary_path = output_dir / "replication_summary.json"

    with summary_path.open("w", encoding="utf-8") as json_file:
        json.dump(replication_summaries, json_file, indent=4)

    print("\n" + "=" * 60)
    print("ALL DQN REPLICATIONS COMPLETED")
    print(f"Summary saved to: {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()