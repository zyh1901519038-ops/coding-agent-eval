"""Merge overlapping appointment ranges."""


def merge_ranges(ranges):
    ordered = sorted((start, end) for start, end in ranges)
    for start, end in ordered:
        if end < start:
            raise ValueError("range end must not precede its start")
    merged = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
