from config_loader import load_config


def test_environment_beats_file():
    merged = load_config({"port": "7000"}, {"PORT": "9000"})
    assert merged["port"] == 9000
    assert isinstance(merged["port"], int)


def test_boolean_coercion_from_file():
    merged = load_config({"debug": "true"}, {})
    assert merged["debug"] is True


def test_float_coercion_from_environment():
    merged = load_config({}, {"TIMEOUT": "12.5"})
    assert merged["timeout"] == 12.5


def test_unknown_keys_are_ignored_and_case_is_insensitive():
    merged = load_config({"Host": "example.test", "unknown": 1}, {"PORT": "8001"})
    assert merged["host"] == "example.test"
    assert merged["port"] == 8001
    assert "unknown" not in merged
