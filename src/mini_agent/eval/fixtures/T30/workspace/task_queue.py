"""In-memory priority task queue."""

import heapq


class TaskQueue:
    def __init__(self):
        self._heap = []
        self._sequence = 0
        self._cancelled = set()

    def push(self, name, priority=0, available_at=0.0):
        self._sequence += 1
        heapq.heappush(self._heap, (-priority, self._sequence, name))

    def cancel(self, name):
        self._cancelled.add(name)

    def pop(self, now=0.0):
        while self._heap:
            _priority, _sequence, name = heapq.heappop(self._heap)
            if name in self._cancelled:
                continue
            return name
        return None
