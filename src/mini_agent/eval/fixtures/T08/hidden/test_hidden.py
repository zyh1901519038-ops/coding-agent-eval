import pytest
from semver import compare_versions


def test_release_outranks_prerelease():
    assert compare_versions("1.0.0", "1.0.0-alpha") == 1


def test_numeric_prerelease_identifiers_compare_numerically():
    assert compare_versions("1.0.0-alpha.2", "1.0.0-alpha.10") == -1


def test_prerelease_is_older_than_release():
    assert compare_versions("2.0.0-rc.1", "2.0.0") == -1


def test_build_metadata_is_ignored():
    assert compare_versions("1.0.0+build.1", "1.0.0+build.2") == 0


def test_leading_zero_core_is_rejected():
    with pytest.raises(ValueError):
        compare_versions("01.0.0", "1.0.0")
