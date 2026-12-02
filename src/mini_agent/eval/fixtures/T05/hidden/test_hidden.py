import pytest
from topo import topological_sort


def test_dependency_order_with_lexicographic_tie_break():
    assert topological_sort(["c", "a", "b"], [("a", "c")]) == ["a", "b", "c"]


def test_independent_nodes_are_lexicographic():
    assert topological_sort(["z", "a", "m"], []) == ["a", "m", "z"]


def test_cycle_raises_value_error():
    with pytest.raises(ValueError):
        topological_sort(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])


def test_unknown_node_raises_value_error():
    with pytest.raises(ValueError):
        topological_sort(["a"], [("a", "missing")])


def test_duplicate_edges_are_harmless():
    assert topological_sort(
        ["x", "y", "a", "b"], [("a", "b"), ("a", "b")]
    ) == ["a", "b", "x", "y"]
