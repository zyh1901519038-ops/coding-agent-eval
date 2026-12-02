"""Small JSON-backed key-value store."""

import json
import os
from pathlib import Path


class KVStore:
    def __init__(self, path):
        self.path = Path(path)
        self._data = {}

    def load(self):
        if not self.path.exists():
            self._data = {}
            return self
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"corrupt key-value file: {self.path}") from error
        if not isinstance(data, dict):
            raise ValueError("key-value file must contain a JSON object")
        self._data = data
        return self

    def get(self, key):
        return self._data.get(key)

    @staticmethod
    def _validate_key(key):
        if not isinstance(key, str):
            raise TypeError("key must be a string")
        if not key:
            raise ValueError("key must not be empty")

    def _persist(self, data):
        payload = json.dumps(data, sort_keys=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)

    def set(self, key, value):
        self._validate_key(key)
        updated = dict(self._data)
        updated[key] = value
        self._persist(updated)
        self._data = updated

    def delete(self, key):
        self._validate_key(key)
        if key not in self._data:
            raise KeyError(key)
        updated = dict(self._data)
        del updated[key]
        self._persist(updated)
        self._data = updated
