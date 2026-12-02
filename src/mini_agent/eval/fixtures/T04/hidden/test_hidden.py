import pytest
from rate_limit import TokenBucket


def test_first_call_does_not_refill_from_the_epoch():
    bucket = TokenBucket(2, 1)
    assert bucket.allow(2, now=10) is True
    assert bucket.allow(1, now=10) is False


def test_tokens_are_capped_at_capacity():
    bucket = TokenBucket(2, 1)
    assert bucket.allow(1, now=10) is True
    assert bucket.tokens <= 2
    assert bucket.allow(5, now=100) is False
    assert bucket.allow(2, now=100) is True


def test_negative_count_is_rejected():
    bucket = TokenBucket(5, 1)
    with pytest.raises(ValueError):
        bucket.allow(-1, now=0)


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        TokenBucket(-1, 1)
    with pytest.raises(ValueError):
        TokenBucket(5, 0)


def test_fractional_refill_is_accumulated():
    bucket = TokenBucket(10, 2)
    assert bucket.allow(10, now=1000) is True
    assert bucket.allow(1, now=1000.25) is False
    assert bucket.allow(1, now=1001.0) is True
