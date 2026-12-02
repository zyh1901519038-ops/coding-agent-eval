import pytest
from cron import expand_expression, expand_field


def test_wildcard_with_step():
    assert expand_field("*/15", 0, 59) == [0, 15, 30, 45]


def test_inclusive_range():
    assert expand_field("1-5", 0, 59) == [1, 2, 3, 4, 5]


def test_comma_list_is_sorted_and_deduplicated():
    assert expand_field("45,0,15,30,15", 0, 59) == [0, 15, 30, 45]


def test_range_with_step():
    assert expand_field("10-20/5", 0, 59) == [10, 15, 20]


def test_out_of_range_value_is_rejected():
    with pytest.raises(ValueError):
        expand_field("60", 0, 59)


def test_full_expression_shape():
    expanded = expand_expression("*/15 0 1 * 1-5")
    assert expanded["minute"] == [0, 15, 30, 45]
    assert expanded["hour"] == [0]
    assert expanded["day"] == [1]
    assert expanded["month"] == list(range(1, 13))
    assert expanded["weekday"] == [1, 2, 3, 4, 5]
