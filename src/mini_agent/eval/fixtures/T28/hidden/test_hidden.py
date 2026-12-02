import kv_store
import pytest
from kv_store import KVStore


def test_empty_key_is_rejected_and_values_round_trip(tmp_path):
    path = tmp_path / "store.json"
    store = KVStore(path).load()
    store.set("a", 1)
    assert store.get("a") == 1
    with pytest.raises(ValueError):
        store.set("", 2)


def test_failed_replace_keeps_old_value(tmp_path, monkeypatch):
    path = tmp_path / "store.json"
    store = KVStore(path).load()
    store.set("a", 1)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(kv_store.os, "replace", boom)
    with pytest.raises(OSError):
        store.set("a", 2)
    assert store.get("a") == 1
    assert KVStore(path).load().get("a") == 1


def test_corrupt_file_raises_value_error(tmp_path):
    path = tmp_path / "store.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        KVStore(path).load()


def test_non_string_key_is_rejected(tmp_path):
    store = KVStore(tmp_path / "store.json").load()
    with pytest.raises(TypeError):
        store.set(1, "value")
