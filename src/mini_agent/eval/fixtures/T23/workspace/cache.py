"""Prefix cache used by the read-through cache layer."""


class PrefixCache:
    def __init__(self):
        self._store = {}

    def get(self, key):
        return self._store.get(key)

    def put(self, key, value):
        self._store[key] = value

    def invalidate(self, pattern):
        for key in list(self._store):
            if pattern.endswith("*") and key.startswith(pattern[:-1]):
                del self._store[key]
            elif key == pattern:
                del self._store[key]

    def size(self):
        return len(self._store)
