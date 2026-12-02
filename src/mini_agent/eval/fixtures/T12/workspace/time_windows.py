"""Compute overlaps between ISO-8601 time windows."""

from datetime import datetime


def _parse_timestamp(value):
    return datetime.strptime(value[:19], "%Y-%m-%dT%H:%M:%S")


def window_overlap(start_a, end_a, start_b, end_b):
    a_start = _parse_timestamp(start_a)
    a_end = _parse_timestamp(end_a)
    b_start = _parse_timestamp(start_b)
    b_end = _parse_timestamp(end_b)
    if a_end < a_start or b_end < b_start:
        raise ValueError("window end must not precede its start")
    overlap = min(a_end, b_end) - max(a_start, b_start)
    return max(0.0, overlap.total_seconds())
