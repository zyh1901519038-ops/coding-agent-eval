"""In-memory priority task queue."""

import heapq
import time


class TaskQueue:
    def __init__(self):
        self._heap = []
        self._sequence = 0
        self._cancelled = {}
        self._active = {}

    def push(self, name, priority=0, available_at=0.0):
        self._sequence += 1
        heapq.heappush(self._heap, (-priority, available_at, self._sequence, name))
        self._active[name] = self._active.get(name, 0) + 1

    def cancel(self, name):
        pending = self._active.get(name, 0)
        if pending <= 0:
            return
        self._cancelled[name] = self._cancelled.get(name, 0) + pending

    def pop(self, now=None):
        now = time.monotonic() if now is None else now
        deferred = []
        result = None
        while self._heap:
            priority, available_at, sequence, name = heapq.heappop(self._heap)
            if available_at > now:
                deferred.append((priority, available_at, sequence, name))
                continue
            self._active[name] -= 1
            if self._active[name] <= 0:
                del self._active[name]
            if self._cancelled.get(name, 0) > 0:
                self._cancelled[name] -= 1
                if self._cancelled[name] == 0:
                    del self._cancelled[name]
                continue
            result = name
            break
        for item in deferred:
            heapq.heappush(self._heap, item)
        return result
