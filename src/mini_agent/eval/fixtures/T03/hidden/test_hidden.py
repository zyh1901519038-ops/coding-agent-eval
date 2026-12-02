import pytest
from merge_ranges import merge_ranges


def test_unsorted_ranges_are_sorted_before_merging():
    assert merge_ranges([[5, 7], [1, 3], [2, 4]]) == [(1, 4), (5, 7)]


def test_containment_and_overlap_are_merged():
    assert merge_ranges([[10, 12], [1, 5], [2, 3], [4, 6]]) == [(1, 6), (10, 12)]


def test_touching_ranges_merge_and_results_are_tuples():
    assert merge_ranges([[1, 2], [2, 3], [4, 5]]) == [(1, 3), (4, 5)]


def test_inverted_range_is_rejected():
    with pytest.raises(ValueError):
        merge_ranges([[5, 2]])


def test_input_is_not_mutated():
    original = [(3, 4), (1, 2), (2, 3)]
    snapshot = list(original)
    assert merge_ranges(original) == [(1, 4)]
    assert original == snapshot
