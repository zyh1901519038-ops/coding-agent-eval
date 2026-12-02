"""Retry backoff for the DAG scheduler."""


def retry_delay(base, attempt, cap):
    if base <= 0:
        raise ValueError("base must be positive")
    if attempt < 0:
        raise ValueError("attempt must not be negative")
    if cap < base:
        raise ValueError("cap must not be smaller than base")
    return min(base * (2**attempt), cap)


def retry_schedule(base, retries, cap):
    if retries < 0:
        raise ValueError("retries must not be negative")
    return [retry_delay(base, attempt, cap) for attempt in range(retries)]
