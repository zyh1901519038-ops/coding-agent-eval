from cache import PrefixCache


def test_middle_wildcard_invalidates_matching_keys():
    cache = PrefixCache()
    cache.put("user:1:profile", "a")
    cache.put("user:2:profile", "b")
    cache.put("user:1:settings", "c")
    cache.invalidate("user:*:profile")
    assert cache.get("user:1:profile") is None
    assert cache.get("user:2:profile") is None
    assert cache.get("user:1:settings") == "c"


def test_question_mark_matches_exactly_one_character():
    cache = PrefixCache()
    cache.put("user:1", "one")
    cache.put("user:10", "ten")
    cache.invalidate("user:?")
    assert cache.get("user:1") is None
    assert cache.get("user:10") == "ten"


def test_trailing_wildcard_and_exact_patterns():
    cache = PrefixCache()
    cache.put("user:1", "one")
    cache.put("user:2", "two")
    cache.put("order:9", "nine")
    cache.invalidate("user:*")
    assert cache.size() == 1
    cache.invalidate("order:9")
    assert cache.size() == 0
    cache.put("user:7:profile", "p")
    cache.invalidate("user:*:profile")
    assert cache.get("user:7:profile") is None
