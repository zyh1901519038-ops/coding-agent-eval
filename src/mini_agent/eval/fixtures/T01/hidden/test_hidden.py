import pytest
from pagination import paginate


def test_first_page_starts_at_zero_offset():
    assert paginate(list(range(5)), 1, 2) == ([0, 1], 3)


def test_second_page_starts_at_page_size():
    assert paginate(list(range(5)), 2, 2) == ([2, 3], 3)


def test_last_page_is_partial_and_total_pages_is_rounded_up():
    assert paginate(list(range(5)), 3, 2) == ([4], 3)


def test_page_zero_is_rejected():
    with pytest.raises(ValueError):
        paginate([1, 2, 3], 0, 2)


def test_tuple_input_keeps_slice_type():
    assert paginate(("a", "b", "c"), 1, 2) == (("a", "b"), 2)
