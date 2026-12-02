import pytest
from text_patch import PatchError, apply_patch


def test_multiple_occurrences_need_an_explicit_expected_count():
    with pytest.raises(PatchError):
        apply_patch("a a", "a", "b")


def test_missing_text_raises_patch_error():
    with pytest.raises(PatchError):
        apply_patch("hello", "absent", "x")


def test_empty_old_text_is_rejected():
    with pytest.raises(ValueError):
        apply_patch("abc", "", "x")


def test_expected_count_is_enforced_and_multiple_replacements_work():
    assert apply_patch("a a", "a", "b", expected=2) == "b b"
    with pytest.raises(PatchError):
        apply_patch("a a", "a", "b", expected=3)
