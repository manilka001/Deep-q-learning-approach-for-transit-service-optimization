
"""Tests for DQN configuration."""

from transit_rl.agents.dqn.config import DQNConfig


def test_default_configuration():
    config = DQNConfig()
    config.validate()

    assert config.hidden_dim_1 == 512
    assert config.hidden_dim_2 == 256
    assert config.learning_rate == 0.0001
    assert config.gamma == 1.0
    assert config.batch_size == 128

    print("PASS: Default DQN configuration is valid.")


def test_invalid_learning_rate():
    config = DQNConfig(learning_rate=-0.001)

    try:
        config.validate()
        raise AssertionError("Expected ValueError.")
    except ValueError:
        pass

    print("PASS: Invalid learning rate is rejected.")


def test_invalid_gamma():
    config = DQNConfig(gamma=1.5)

    try:
        config.validate()
        raise AssertionError("Expected ValueError.")
    except ValueError:
        pass

    print("PASS: Invalid gamma is rejected.")


def test_invalid_epsilon():
    config = DQNConfig(epsilon_start=0.5, epsilon_end=0.8)

    try:
        config.validate()
        raise AssertionError("Expected ValueError.")
    except ValueError:
        pass

    print("PASS: Invalid epsilon configuration is rejected.")


def test_independent_configurations():
    config_1 = DQNConfig()
    config_2 = DQNConfig(batch_size=64)

    assert config_1.batch_size == 128
    assert config_2.batch_size == 64

    print("PASS: DQN configurations are independent.")


def run_tests():
    print("\nDQN CONFIGURATION TESTS")
    print("=" * 40)

    test_default_configuration()
    test_invalid_learning_rate()
    test_invalid_gamma()
    test_invalid_epsilon()
    test_independent_configurations()

    print("=" * 40)
    print("ALL DQN CONFIGURATION TESTS PASSED")


if __name__ == "__main__":
    run_tests()
