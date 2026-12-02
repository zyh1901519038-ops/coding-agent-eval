"""Retry helper used by flaky integration calls."""

from time import sleep


def retry(max_attempts=3, exceptions=(Exception,), delay=0.0):
    def decorator(function):
        def wrapper(*args, **kwargs):
            for _attempt in range(max_attempts):
                try:
                    return function(*args, **kwargs)
                except exceptions as error:
                    last_error = error
                    sleep(delay)
            raise last_error

        return wrapper

    return decorator
