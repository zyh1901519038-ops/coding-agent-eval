import pytest
from lru import LRUCache


def test_get_refreshes_recency():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("b") == -1
    assert cache.get("a") == 1


def test_update_refreshes_recency():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)
    cache.put("c", 3)
    assert cache.get("b") == -1
    assert cache.get("a") == 10


def test_zero_capacity_is_a_noop_cache():
    cache = LRUCache(0)
    cache.put("a", 1)
    assert cache.get("a") == -1


def test_negative_capacity_is_rejected():
    with pytest.raises(ValueError):
        LRUCache(-1)
