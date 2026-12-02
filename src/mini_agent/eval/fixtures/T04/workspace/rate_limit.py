"""Token bucket rate limiter used by the API gateway."""

import time


class TokenBucket:
    def __init__(self, capacity, refill_rate):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = float(capacity)
        self.updated_at = 0.0

    def allow(self, count=1, now=None):
        now = time.monotonic() if now is None else float(now)
        elapsed = max(0.0, now - self.updated_at)
        self.tokens += elapsed * self.refill_rate
        self.updated_at = now
        if count <= self.tokens:
            self.tokens -= count
            return True
        return False
