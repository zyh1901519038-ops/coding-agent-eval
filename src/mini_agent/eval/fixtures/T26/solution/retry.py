"""Retry helper used by flaky integration calls."""

from functools import wraps
from time import sleep


def retry(max_attempts=3, exceptions=(Exception,), delay=0.0):
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    def decorator(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return function(*args, **kwargs)
                except exceptions as error:
                    last_error = error
                    if attempt == max_attempts:
                        break
                    sleep(delay)
            assert last_error is not None
            raise last_error

        return wrapper

    return decorator
