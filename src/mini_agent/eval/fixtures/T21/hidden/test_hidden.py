import pytest
from scheduler import retry_delay, retry_schedule


def test_first_attempt_uses_base_delay():
    assert retry_delay(5, 0, 60) == 5


def test_attempt_doubles_the_delay():
    assert retry_delay(5, 3, 60) == 40


def test_delay_is_capped():
    assert retry_delay(5, 5, 60) == 60


def test_schedule_lists_each_retry_delay():
    assert retry_schedule(5, 4, 60) == [5, 10, 20, 40]


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        retry_delay(0, 0, 10)
    with pytest.raises(ValueError):
        retry_delay(5, -1, 10)
    with pytest.raises(ValueError):
        retry_delay(5, 0, 4)
