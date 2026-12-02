
"""Integration tests for the DQN agent."""

import numpy as np
import torch

from transit_rl.agents.dqn.agent import DQNAgent
from transit_rl.agents.dqn.config import DQNConfig
from transit_rl.agents.dqn.action_encoder import ActionEncoder

from transit_rl.environment.actions import (
    Action,
    ADD_STOP,
    END_ROUTE,
    FINISH_PLAN,
)


STATE_DIM = 8


class DummyStateEncoder:
    """Simple encoder used only for testing the DQN agent."""

    def encode(self, state):
        return np.asarray(state, dtype=np.float32)


def create_agent():
    """Create a small DQN agent for testing."""

    config = DQNConfig(
        hidden_dim_1=32,
        hidden_dim_2=16,
        learning_rate=0.0001,
        gamma=1.0,
        replay_buffer_capacity=100,
        batch_size=4,
        learning_starts=4,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=1000,
        target_update_interval=1,
        train_frequency=1,
        seed=42,
    )

    state_encoder = DummyStateEncoder()

    action_encoder = ActionEncoder(
        num_stops=15,
        max_routes=8,
    )

    return DQNAgent(
        state_dim=STATE_DIM,
        state_encoder=state_encoder,
        action_encoder=action_encoder,
        config=config,
        device="cpu",
    )


def create_state(value=0.0):
    return np.full(STATE_DIM, value, dtype=np.float32)


def test_agent_initialization():
    agent = create_agent()

    assert agent.state_dim == STATE_DIM
    assert agent.action_dim == 50

    assert len(agent.replay_buffer) == 0

    # Online and target networks should initially have identical weights.
    for online_param, target_param in zip(
        agent.online_network.parameters(),
        agent.target_network.parameters(),
    ):
        assert torch.equal(online_param, target_param)

    print("PASS: Agent initializes correctly.")


def test_valid_action_selection():
    agent = create_agent()

    state = create_state()

    valid_actions = [
        Action(ADD_STOP, 2),
        Action(ADD_STOP, 5),
        Action(END_ROUTE),
    ]

    # Test both exploration and exploitation.
    for _ in range(50):
        action = agent.select_action(
            state=state,
            valid_actions=valid_actions,
            explore=True,
        )

        assert action in valid_actions

    for _ in range(50):
        action = agent.select_action(
            state=state,
            valid_actions=valid_actions,
            explore=False,
        )

        assert action in valid_actions

    print("PASS: Agent selects only valid actions.")


def test_empty_valid_actions():
    agent = create_agent()

    try:
        agent.select_action(
            state=create_state(),
            valid_actions=[],
        )
        raise AssertionError("Expected ValueError for empty valid actions.")

    except ValueError:
        pass

    print("PASS: Empty valid-action lists are rejected.")


def test_experience_storage():
    agent = create_agent()

    state = create_state(0.1)
    next_state = create_state(0.2)

    action = Action(ADD_STOP, 2)

    next_valid_actions = [
        Action(ADD_STOP, 3),
        Action(END_ROUTE),
    ]

    agent.remember(
        state=state,
        action=action,
        reward=1.5,
        next_state=next_state,
        done=False,
        next_valid_actions=next_valid_actions,
    )

    assert len(agent.replay_buffer) == 1
    assert agent.total_steps == 1

    experience = agent.replay_buffer.buffer[0]

    assert experience.action == 1
    assert experience.reward == 1.5
    assert experience.done is False

    assert experience.next_valid_actions == (
        2,
        16,
    )

    print("PASS: Agent stores experiences correctly.")


def test_terminal_transition_storage():
    agent = create_agent()

    agent.remember(
        state=create_state(),
        action=Action(FINISH_PLAN),
        reward=2.0,
        next_state=None,
        done=True,
        next_valid_actions=[],
    )

    experience = agent.replay_buffer.buffer[0]

    assert experience.done is True
    assert experience.next_state is None
    assert experience.next_valid_actions == ()

    print("PASS: Terminal transitions are stored correctly.")


def test_epsilon_decay():
    agent = create_agent()

    initial_epsilon = agent.epsilon

    assert initial_epsilon == 1.0

    agent.total_steps = 500

    middle_epsilon = agent.epsilon

    assert 0.05 < middle_epsilon < 1.0

    agent.total_steps = 1000

    final_epsilon = agent.epsilon

    assert abs(final_epsilon - 0.05) < 1e-9

    print("PASS: Epsilon decays correctly.")


def test_training_step():
    agent = create_agent()

    # Add enough experiences to start learning.
    for i in range(4):
        state = create_state(i * 0.1)
        next_state = create_state((i + 1) * 0.1)

        agent.remember(
            state=state,
            action=Action(ADD_STOP, 2),
            reward=float(i),
            next_state=next_state,
            done=False,
            next_valid_actions=[
                Action(ADD_STOP, 3),
                Action(END_ROUTE),
            ],
        )

    assert len(agent.replay_buffer) == 4

    loss = agent.train_step()

    assert loss is not None
    assert np.isfinite(loss)
    assert loss >= 0.0

    assert agent.gradient_steps == 1

    print(f"PASS: DQN training update completed. Loss: {loss:.6f}")


def test_target_network_update():
    agent = create_agent()

    # Change online network weights.
    with torch.no_grad():
        for parameter in agent.online_network.parameters():
            parameter.add_(1.0)

    # Verify that networks are now different.
    different = any(
        not torch.equal(online_param, target_param)
        for online_param, target_param in zip(
            agent.online_network.parameters(),
            agent.target_network.parameters(),
        )
    )

    assert different

    agent.update_target_network()

    # Verify that target network now matches online network.
    for online_param, target_param in zip(
        agent.online_network.parameters(),
        agent.target_network.parameters(),
    ):
        assert torch.equal(online_param, target_param)

    print("PASS: Target network synchronization works.")


def run_tests():
    print("\nDQN AGENT TESTS")
    print("=" * 45)

    test_agent_initialization()
    test_valid_action_selection()
    test_empty_valid_actions()
    test_experience_storage()
    test_terminal_transition_storage()
    test_epsilon_decay()
    test_training_step()
    test_target_network_update()

    print("=" * 45)
    print("ALL DQN AGENT TESTS PASSED")


if __name__ == "__main__":
    run_tests()
