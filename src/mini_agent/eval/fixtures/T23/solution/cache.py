"""Prefix cache used by the read-through cache layer."""

from fnmatch import fnmatchcase


class PrefixCache:
    def __init__(self):
        self._store = {}

    def get(self, key):
        return self._store.get(key)

    def put(self, key, value):
        self._store[key] = value

    def invalidate(self, pattern):
        if "*" not in pattern and "?" not in pattern:
            self._store.pop(pattern, None)
            return
        for key in list(self._store):
            if fnmatchcase(key, pattern):
                del self._store[key]

    def size(self):
        return len(self._store)
