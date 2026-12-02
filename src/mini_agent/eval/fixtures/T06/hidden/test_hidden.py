from json_merge import deep_merge


def test_calls_are_isolated():
    assert deep_merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
    assert deep_merge({"c": 3}, {"d": 4}) == {"c": 3, "d": 4}


def test_three_calls_do_not_accumulate():
    assert deep_merge({"a": 1}, {}) == {"a": 1}
    assert deep_merge({"b": 2}, {}) == {"b": 2}
    assert deep_merge({"c": 3}, {"d": 4}) == {"c": 3, "d": 4}


def test_nested_merge_is_correct_and_isolated():
    merged = deep_merge(
        {"db": {"host": "localhost", "port": 5432}},
        {"db": {"port": 6432, "ssl": True}},
    )
    assert merged == {"db": {"host": "localhost", "port": 6432, "ssl": True}}
    assert deep_merge({"x": 1}, {"y": 2}) == {"x": 1, "y": 2}


def test_inputs_are_not_mutated():
    base = {"db": {"host": "localhost"}, "tags": ["a"]}
    override = {"db": {"port": 1}, "tags": ["b"]}
    merged = deep_merge(base, override)
    assert merged == {"db": {"host": "localhost", "port": 1}, "tags": ["b"]}
    assert base == {"db": {"host": "localhost"}, "tags": ["a"]}
    assert override == {"db": {"port": 1}, "tags": ["b"]}
    assert deep_merge({"fresh": True}, {}) == {"fresh": True}
