
"""Tests for the DQN Q-network."""

import torch

from transit_rl.agents.dqn.q_network import QNetwork


def test_network_initialization():
    network = QNetwork(
        state_dim=2291,
        action_dim=50,
    )

    assert isinstance(network, QNetwork)

    print("PASS: Q-network initialized successfully.")


def test_single_state():
    network = QNetwork(
        state_dim=2291,
        action_dim=50,
    )

    state = torch.rand(1, 2291)
    q_values = network(state)

    assert q_values.shape == (1, 50)
    assert torch.isfinite(q_values).all()

    print("PASS: Single state produces 50 finite Q-values.")


def test_batch_states():
    network = QNetwork(
        state_dim=2291,
        action_dim=50,
    )

    batch_size = 32
    states = torch.rand(batch_size, 2291)

    q_values = network(states)

    assert q_values.shape == (32, 50)
    assert torch.isfinite(q_values).all()

    print("PASS: Batch of 32 states produces correct output.")


def test_gradient_calculation():
    network = QNetwork(
        state_dim=2291,
        action_dim=50,
    )

    states = torch.rand(8, 2291)
    q_values = network(states)

    loss = q_values.mean()
    loss.backward()

    for parameter in network.parameters():
        assert parameter.grad is not None

    print("PASS: Gradients are calculated successfully.")


def test_invalid_input():
    network = QNetwork(
        state_dim=2291,
        action_dim=50,
    )

    # Incorrect input dimension.
    try:
        network(torch.rand(1, 100))
        raise AssertionError("Expected ValueError for incorrect input size.")
    except ValueError:
        pass

    # Incorrect tensor dimensionality.
    try:
        network(torch.rand(2291))
        raise AssertionError("Expected ValueError for 1D input.")
    except ValueError:
        pass

    print("PASS: Invalid input shapes are rejected.")


def run_tests():
    print("\nDQN Q-NETWORK TESTS")
    print("=" * 35)

    test_network_initialization()
    test_single_state()
    test_batch_states()
    test_gradient_calculation()
    test_invalid_input()

    print("=" * 35)
    print("ALL Q-NETWORK TESTS PASSED")


if __name__ == "__main__":
    run_tests()
