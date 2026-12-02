"""Small JSON-backed key-value store."""

import json
from pathlib import Path


class KVStore:
    def __init__(self, path):
        self.path = Path(path)
        self._data = {}

    def load(self):
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._data = {}
        return self

    def get(self, key):
        return self._data.get(key)

    def set(self, key, value):
        self._data[key] = value
        self.path.write_text(json.dumps(self._data), encoding="utf-8")

    def delete(self, key):
        del self._data[key]
        self.path.write_text(json.dumps(self._data), encoding="utf-8")
