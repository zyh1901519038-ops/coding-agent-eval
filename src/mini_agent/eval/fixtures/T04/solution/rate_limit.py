"""Token bucket rate limiter used by the API gateway."""

import time


class TokenBucket:
    def __init__(self, capacity, refill_rate):
        if capacity < 0:
            raise ValueError("capacity must not be negative")
        if refill_rate <= 0:
            raise ValueError("refill_rate must be positive")
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = float(capacity)
        self.updated_at = None

    def allow(self, count=1, now=None):
        if count < 0:
            raise ValueError("count must not be negative")
        now = time.monotonic() if now is None else float(now)
        if self.updated_at is None:
            self.updated_at = now
        elapsed = max(0.0, now - self.updated_at)
        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_rate)
        self.updated_at = now
        if count <= self.tokens:
            self.tokens -= count
            return True
        return False
