
from time_windows import window_overlap


def test_offsets_are_applied_before_comparison():
    assert (
        window_overlap(
            "2024-01-01T09:00:00+02:00",
            "2024-01-01T10:00:00+02:00",
            "2024-01-01T07:30:00+00:00",
            "2024-01-01T08:30:00+00:00",
        )
        == 1800.0
    )


def test_fractional_seconds_are_preserved():
    assert (
        window_overlap(
            "2024-01-01T10:00:00.500+00:00",
            "2024-01-01T10:00:01.500+00:00",
            "2024-01-01T10:00:01.000+00:00",
            "2024-01-01T10:00:02.000+00:00",
        )
        == 0.5
    )


def test_negative_offset_crossing_midnight():
    assert (
        window_overlap(
            "2024-01-01T23:30:00-02:00",
            "2024-01-01T23:59:00-02:00",
            "2024-01-02T01:45:00+00:00",
            "2024-01-02T02:15:00+00:00",
        )
        == 840.0
    )


def test_negative_offset_overlap_in_utc_space():
    assert (
        window_overlap(
            "2024-06-01T00:30:00-05:00",
            "2024-06-01T01:30:00-05:00",
            "2024-06-01T05:45:00+00:00",
            "2024-06-01T06:45:00+00:00",
        )
        == 2700.0
    )


def test_naive_timestamp_is_treated_as_utc():
    assert (
        window_overlap(
            "2024-03-01T10:00:00",
            "2024-03-01T10:30:00",
            "2024-03-01T11:15:00+01:00",
            "2024-03-01T11:45:00+01:00",
        )
        == 900.0
    )
