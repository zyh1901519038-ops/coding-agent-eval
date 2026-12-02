"""Retry backoff for the DAG scheduler."""


def retry_delay(base, attempt, cap):
    return base * (2 ** (attempt + 1))


def retry_schedule(base, retries, cap):
    return [retry_delay(base, attempt, cap) for attempt in range(retries)]
