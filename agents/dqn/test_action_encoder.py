
"""Tests for the DQN action encoder."""

from transit_rl.agents.dqn.action_encoder import ActionEncoder
from transit_rl.environment.actions import (
    Action,
    ADD_STOP,
    REMOVE_LAST_STOP,
    END_ROUTE,
    INCREASE_FREQUENCY,
    DECREASE_FREQUENCY,
    KEEP_ROUTE,
    REMOVE_ROUTE,
    FINISH_PLAN,
)


def test_action_count():
    encoder = ActionEncoder(num_stops=15, max_routes=8)

    assert encoder.num_actions == 50
    print("PASS: Correct number of actions (50).")


def test_action_indexes():
    encoder = ActionEncoder(num_stops=15, max_routes=8)

    expected = {
        Action(ADD_STOP, 1): 0,
        Action(ADD_STOP, 15): 14,
        Action(REMOVE_LAST_STOP): 15,
        Action(END_ROUTE): 16,
        Action(INCREASE_FREQUENCY, 0): 17,
        Action(INCREASE_FREQUENCY, 7): 24,
        Action(DECREASE_FREQUENCY, 0): 25,
        Action(DECREASE_FREQUENCY, 7): 32,
        Action(KEEP_ROUTE, 0): 33,
        Action(KEEP_ROUTE, 7): 40,
        Action(REMOVE_ROUTE, 0): 41,
        Action(REMOVE_ROUTE, 7): 48,
        Action(FINISH_PLAN): 49,
    }

    for action, expected_index in expected.items():
        actual_index = encoder.encode(action)
        assert actual_index == expected_index, (
            f"{action}: expected {expected_index}, got {actual_index}"
        )

    print("PASS: All expected action indexes are correct.")


def test_round_trip():
    encoder = ActionEncoder(num_stops=15, max_routes=8)

    for index in range(encoder.num_actions):
        action = encoder.decode(index)
        recovered_index = encoder.encode(action)

        assert recovered_index == index

    print("PASS: All 50 actions successfully round-trip.")


def test_valid_action_encoding():
    encoder = ActionEncoder(num_stops=15, max_routes=8)

    valid_actions = [
        Action(ADD_STOP, 2),
        Action(ADD_STOP, 5),
        Action(END_ROUTE),
    ]

    indexes = encoder.encode_valid_actions(valid_actions)

    expected = [1, 4, 16]

    assert indexes.tolist() == expected
    print("PASS: Valid actions are correctly converted to indexes.")


def test_invalid_actions():
    encoder = ActionEncoder(num_stops=15, max_routes=8)

    # Unsupported action type.
    try:
        encoder.encode(Action("UNKNOWN_ACTION"))
        raise AssertionError("Expected ValueError for unknown action.")
    except ValueError:
        pass

    # Invalid stop ID.
    try:
        encoder.encode(Action(ADD_STOP, 16))
        raise AssertionError("Expected ValueError for invalid stop ID.")
    except ValueError:
        pass

    # Invalid route index.
    try:
        encoder.encode(Action(KEEP_ROUTE, 8))
        raise AssertionError("Expected ValueError for invalid route index.")
    except ValueError:
        pass

    # Invalid DQN output index.
    try:
        encoder.decode(50)
        raise AssertionError("Expected ValueError for invalid index.")
    except ValueError:
        pass

    print("PASS: Invalid actions and indexes are rejected.")


def run_tests():
    print("\nDQN ACTION ENCODER TESTS")
    print("=" * 35)

    test_action_count()
    test_action_indexes()
    test_round_trip()
    test_valid_action_encoding()
    test_invalid_actions()

    print("=" * 35)
    print("ALL ACTION ENCODER TESTS PASSED")


if __name__ == "__main__":
    run_tests()
