
"""Tests for the DQN replay buffer."""

import numpy as np

from transit_rl.agents.dqn.replay_buffer import ReplayBuffer


def test_add_experience():
    buffer = ReplayBuffer(capacity=100, seed=42)

    state = np.zeros(2291, dtype=np.float32)
    next_state = np.ones(2291, dtype=np.float32)

    buffer.add(
        state=state,
        action=5,
        reward=1.5,
        next_state=next_state,
        done=False,
        next_valid_actions=[2, 5, 10],
    )

    assert len(buffer) == 1

    experience = buffer.buffer[0]

    assert experience.action == 5
    assert experience.reward == 1.5
    assert experience.done is False
    assert experience.next_valid_actions == (2, 5, 10)

    print("PASS: Experience stored correctly.")


def test_terminal_experience():
    buffer = ReplayBuffer(capacity=100)

    state = np.zeros(2291, dtype=np.float32)

    buffer.add(
        state=state,
        action=49,
        reward=2.0,
        next_state=None,
        done=True,
        next_valid_actions=[],
    )

    experience = buffer.buffer[0]

    assert experience.done is True
    assert experience.next_state is None
    assert experience.next_valid_actions == ()

    print("PASS: Terminal experience stored correctly.")


def test_random_sampling():
    buffer = ReplayBuffer(capacity=100, seed=42)

    for i in range(20):
        state = np.full(2291, i, dtype=np.float32)
        next_state = np.full(2291, i + 1, dtype=np.float32)

        buffer.add(
            state=state,
            action=i % 50,
            reward=float(i),
            next_state=next_state,
            done=False,
            next_valid_actions=[0, 1],
        )

    batch = buffer.sample(5)

    assert len(batch) == 5

    sampled_rewards = [experience.reward for experience in batch]

    assert len(set(sampled_rewards)) == 5

    print("PASS: Random sampling returns unique experiences.")


def test_capacity_limit():
    buffer = ReplayBuffer(capacity=5)

    for i in range(10):
        state = np.full(2291, i, dtype=np.float32)
        next_state = np.full(2291, i + 1, dtype=np.float32)

        buffer.add(
            state=state,
            action=0,
            reward=float(i),
            next_state=next_state,
            done=False,
            next_valid_actions=[0],
        )

    assert len(buffer) == 5

    # Oldest experiences should have been removed.
    stored_rewards = [experience.reward for experience in buffer.buffer]

    assert stored_rewards == [5.0, 6.0, 7.0, 8.0, 9.0]

    print("PASS: Buffer respects its maximum capacity.")


def test_readiness():
    buffer = ReplayBuffer(capacity=100)

    assert not buffer.is_ready(4)

    for i in range(4):
        state = np.zeros(2291, dtype=np.float32)

        buffer.add(
            state=state,
            action=0,
            reward=0.0,
            next_state=state,
            done=False,
            next_valid_actions=[0],
        )

    assert buffer.is_ready(4)

    print("PASS: Buffer readiness is checked correctly.")


def test_state_copy():
    buffer = ReplayBuffer(capacity=10)

    state = np.zeros(2291, dtype=np.float32)
    next_state = np.ones(2291, dtype=np.float32)

    buffer.add(
        state=state,
        action=0,
        reward=1.0,
        next_state=next_state,
        done=False,
        next_valid_actions=[0],
    )

    state[:] = 99
    next_state[:] = 99

    experience = buffer.buffer[0]

    assert np.all(experience.state == 0)
    assert np.all(experience.next_state == 1)

    print("PASS: Stored states are independent copies.")


def test_invalid_terminal_transition():
    buffer = ReplayBuffer(capacity=10)

    state = np.zeros(2291, dtype=np.float32)

    try:
        buffer.add(
            state=state,
            action=0,
            reward=1.0,
            next_state=state,
            done=True,
            next_valid_actions=[],
        )
        raise AssertionError("Expected ValueError for terminal next_state.")
    except ValueError:
        pass

    print("PASS: Invalid terminal transitions are rejected.")


def run_tests():
    print("\nDQN REPLAY BUFFER TESTS")
    print("=" * 40)

    test_add_experience()
    test_terminal_experience()
    test_random_sampling()
    test_capacity_limit()
    test_readiness()
    test_state_copy()
    test_invalid_terminal_transition()

    print("=" * 40)
    print("ALL REPLAY BUFFER TESTS PASSED")


if __name__ == "__main__":
    run_tests()
