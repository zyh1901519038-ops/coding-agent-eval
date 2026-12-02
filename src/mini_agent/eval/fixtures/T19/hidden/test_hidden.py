from router import compile_routes


def test_explicit_order_beats_root_prefix():
    dispatch = compile_routes(
        [
            {"name": "root", "path": "/", "order": 20},
            {"name": "api", "path": "/api", "order": 10},
        ]
    )
    assert dispatch("/api/users") == "api"


def test_catch_all_matches_when_nothing_else_does():
    dispatch = compile_routes(
        [
            {"name": "api", "path": "/api", "order": 10},
            {"name": "catchall", "path": "*", "order": 0},
        ]
    )
    assert dispatch("/other/path") == "catchall"


def test_longer_prefix_wins_a_tie():
    dispatch = compile_routes(
        [
            {"name": "api", "path": "/api", "order": 10},
            {"name": "users", "path": "/api/users", "order": 10},
        ]
    )
    assert dispatch("/api/users/1") == "users"


def test_catch_all_is_last_even_with_low_order():
    dispatch = compile_routes(
        [
            {"name": "fallback", "path": "*", "order": 10},
            {"name": "health", "path": "/health", "order": 20},
        ]
    )
    assert dispatch("/anything") == "fallback"
