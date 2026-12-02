import pytest
from machine import InvalidTransition, StateMachine


def test_invalid_transition_is_rejected_after_valid_one():
    machine = StateMachine()
    assert machine.transition("submitted") == "submitted"
    with pytest.raises(InvalidTransition):
        machine.transition("archived")
    assert machine.state == "submitted"


def test_unknown_initial_state_is_rejected():
    with pytest.raises(ValueError):
        StateMachine("bogus")


def test_self_transition_is_rejected():
    machine = StateMachine()
    with pytest.raises(InvalidTransition):
        machine.transition("draft")


def test_can_is_pure_and_unknown_target_is_rejected():
    machine = StateMachine()
    assert machine.can("submitted") is True
    assert machine.can("approved") is False
    assert machine.state == "draft"
    with pytest.raises(ValueError):
        machine.transition("nonsense")
    assert machine.state == "draft"
