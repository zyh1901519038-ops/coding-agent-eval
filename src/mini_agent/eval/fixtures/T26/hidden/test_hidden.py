import pytest
import retry as retry_module
from retry import retry


def test_retries_configured_exception_and_preserves_metadata():
    calls = []

    @retry(max_attempts=3, exceptions=(ValueError,), delay=0.0)
    def boom():
        """doc"""
        calls.append(1)
        raise ValueError("nope")

    with pytest.raises(ValueError):
        boom()
    assert len(calls) == 3
    assert boom.__name__ == "boom"
    assert boom.__doc__ == "doc"


def test_does_not_retry_unlisted_exceptions():
    calls = []

    @retry(max_attempts=3, exceptions=(ValueError,))
    def keyed():
        """keyed doc"""
        calls.append(1)
        raise KeyError("missing")

    with pytest.raises(KeyError):
        keyed()
    assert len(calls) == 1
    assert keyed.__name__ == "keyed"


def test_returns_first_success_after_failures():
    calls = []

    @retry(max_attempts=3, exceptions=(ValueError,))
    def flaky():
        """flaky doc"""
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("retry me")
        return "ok"

    assert flaky() == "ok"
    assert len(calls) == 3
    assert flaky.__name__ == "flaky"


def test_sleeps_only_between_attempts(monkeypatch):
    sleeps = []
    monkeypatch.setattr(retry_module, "sleep", sleeps.append)

    @retry(max_attempts=3, exceptions=(ValueError,), delay=0.5)
    def always():
        raise ValueError("always")

    with pytest.raises(ValueError):
        always()
    assert sleeps == [0.5, 0.5]


def test_zero_attempts_is_rejected():
    with pytest.raises(ValueError):
        retry(max_attempts=0)
