EXPECTED-BACKOFF-CAP: delay(attempt) = min(base * 2**attempt, cap), starting at attempt 0. retry_schedule returns one delay per retry.

## Scheduler incident

Workers were asked to retry after 10s but waited 20s, and later attempts ignored the 60s ceiling entirely.
