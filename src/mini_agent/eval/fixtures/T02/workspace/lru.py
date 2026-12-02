"""Fixed-capacity least-recently-used cache."""

from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self._items = OrderedDict()

    def get(self, key):
        if key not in self._items:
            return -1
        return self._items[key]

    def put(self, key, value):
        if key in self._items:
            self._items[key] = value
        elif len(self._items) >= self.capacity:
            self._items.popitem(last=False)
        self._items[key] = value
