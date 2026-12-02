import pytest
from rbac import resolve_permission


def test_deny_overrides_allow_from_parent():
    tree = {
        "child": {"parents": ["parent"], "allow": ["read"]},
        "parent": {"deny": ["read"]},
    }
    assert resolve_permission(tree, "child", "read") is False


def test_deny_on_second_parent_wins():
    tree = {
        "child": {"parents": ["allows", "denies"]},
        "allows": {"allow": ["read"]},
        "denies": {"deny": ["read"]},
    }
    assert resolve_permission(tree, "child", "read") is False


def test_cycle_raises_value_error():
    tree = {"a": {"parents": ["b"]}, "b": {"parents": ["a"]}}
    with pytest.raises(ValueError):
        resolve_permission(tree, "a", "read")


def test_allow_and_deny_on_same_role_denies():
    tree = {"role": {"allow": ["write"], "deny": ["write"]}}
    assert resolve_permission(tree, "role", "write") is False
