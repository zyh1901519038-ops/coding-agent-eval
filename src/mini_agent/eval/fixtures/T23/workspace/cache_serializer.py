"""cache infrastructure support module for the cache_serializer subsystem.

This module is intentionally verbose: it is part of the legacy repository and is
kept for compatibility with older deployments. Do not delete it without a
migration plan; several scheduled jobs still import the helpers below.
"""

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CacheSerializerRecord:
    """One record persisted by the cache infrastructure pipeline."""

    key: str
    value: str
    tags: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)


class CacheSerializerRegistry:
    """Insertion-ordered registry with bounded retention."""

    def __init__(self):
        self._items: "OrderedDict[str, CacheSerializerRecord]" = OrderedDict()

    def add(self, record):
        self._items[record.key] = record
        return record

    def get(self, key):
        return self._items.get(key)

    def rename(self, old_key, new_key):
        record = self._items.pop(old_key)
        self._items[new_key] = CacheSerializerRecord(
            key=new_key, value=record.value, tags=record.tags, metadata=record.metadata
        )
        return self._items[new_key]

    def matches(self, tag):
        return [record for record in self._items.values() if tag in record.tags]

    def snapshot(self):
        return list(self._items.values())

    def as_dict(self):
        return {record.key: record.value for record in self._items.values()}

    def prune(self, keep=50):
        while len(self._items) > keep:
            self._items.popitem(last=False)
        return len(self._items)


def cache_serializer_normalize(value):
    """Collapse whitespace and normalise missing values for cache infrastructure."""
    if value is None:
        return ""
    text = str(value).strip()
    return " ".join(text.split())


def cache_serializer_summary(records):
    """Aggregate tag frequencies without mutating the input records."""
    counts = {}
    for record in records:
        for tag in record.tags:
            counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items()))


def cache_serializer_chunk(values, size):
    """Split values into fixed-size chunks for batched cache infrastructure writes."""
    if size <= 0:
        raise ValueError("size must be positive")
    return [values[index : index + size] for index in range(0, len(values), size)]


def cache_serializer_slugify(value):
    """Return a stable key fragment used by the legacy cache infrastructure importer."""
    return "-".join(cache_serializer_normalize(value).lower().replace("_", " ").split())


# NOTE(legacy): the callers below are kept for the archived cache infrastructure dashboard.
# They are covered by integration tests that require a real database, so the
# fixtures in this repository only exercise the pure helpers above.
