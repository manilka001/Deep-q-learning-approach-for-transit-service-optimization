
"""
DQN trainer for transit network and frequency optimization.
"""

from typing import Dict, List

import numpy as np

from transit_rl.environment.transit_environment import TransitEnvironment

from transit_rl.agents.dqn.agent import DQNAgent


class DQNTrainer:
    """Manages DQN training across multiple episodes."""

    def __init__(
        self,
        env: TransitEnvironment,
        agent: DQNAgent,
        num_episodes: int,
    ) -> None:

        if num_episodes <= 0:
            raise ValueError("num_episodes must be positive.")

        self.env = env
        self.agent = agent
        self.num_episodes = num_episodes

        self.episode_rewards: List[float] = []
        self.episode_steps: List[int] = []
        self.episode_losses: List[float] = []

    def train(self) -> Dict[str, List[float]]:
        """Train the DQN agent for the configured number of episodes."""

        print("\nStarting DQN training")
        print("=" * 50)

        for episode in range(1, self.num_episodes + 1):

            state = self.env.reset()

            total_reward = 0.0
            total_steps = 0
            episode_losses = []

            done = False

            while not done:

                # 1. Get valid actions from the environment.
                valid_actions = self.env.valid_actions()

                if not valid_actions:
                    raise RuntimeError(
                        "Environment returned no valid actions "
                        "before episode termination."
                    )

                # 2. Select an action using epsilon-greedy.
                action = self.agent.select_action(
                    state=state,
                    valid_actions=valid_actions,
                    explore=True,
                )

                # 3. Execute action in the environment.
                result = self.env.step(action)

                # 4. Get valid actions for the next state.
                if result.done:
                    next_valid_actions = []
                else:
                    next_valid_actions = self.env.valid_actions()

                # 5. Store the transition.
                self.agent.remember(
                    state=state,
                    action=action,
                    reward=result.reward,
                    next_state=result.next_state,
                    done=result.done,
                    next_valid_actions=next_valid_actions,
                )

                # 6. Train the DQN agent.
                loss = self.agent.train_step()

                if loss is not None:
                    episode_losses.append(loss)

                # 7. Update episode statistics.
                total_reward += result.reward
                total_steps += 1

                # 8. Move to the next state.
                state = result.next_state
                done = result.done

            # Episode completed.
            mean_loss = (
                float(np.mean(episode_losses))
                if episode_losses
                else 0.0
            )

            self.episode_rewards.append(total_reward)
            self.episode_steps.append(total_steps)
            self.episode_losses.append(mean_loss)

            # Print progress.
            if episode == 1 or episode % 10 == 0:
                recent_rewards = self.episode_rewards[-10:]

                average_reward = float(
                    np.mean(recent_rewards)
                )

                print(
                    f"Episode {episode}/{self.num_episodes} | "
                    f"Reward: {total_reward:.4f} | "
                    f"Average reward (last 10): "
                    f"{average_reward:.4f} | "
                    f"Steps: {total_steps} | "
                    f"Loss: {mean_loss:.6f} | "
                    f"Epsilon: {self.agent.epsilon:.4f}"
                )

        print("=" * 50)
        print("DQN training completed.")

        return {
            "episode_rewards": self.episode_rewards,
            "episode_steps": self.episode_steps,
            "episode_losses": self.episode_losses,
        }
