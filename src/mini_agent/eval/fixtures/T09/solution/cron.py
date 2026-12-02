"""Expand five-field cron expressions into concrete values."""

import re

_STEP = re.compile(r"^(.+?)/(\d+)$")


def _parse_term(term, minimum, maximum):
    term = term.strip()
    if not term:
        raise ValueError("empty cron term")
    step = 1
    match = _STEP.match(term)
    if match is not None:
        term = match.group(1)
        step = int(match.group(2))
        if step <= 0:
            raise ValueError("cron step must be positive")
    if term == "*":
        start, end = minimum, maximum
    elif "-" in term:
        left, _, right = term.partition("-")
        start, end = int(left), int(right)
    else:
        start = end = int(term)
    if start < minimum or end > maximum or start > end:
        raise ValueError(f"cron term out of range: {term}")
    return list(range(start, end + 1, step))


def expand_field(field, minimum, maximum):
    values = set()
    for term in field.split(","):
        values.update(_parse_term(term, minimum, maximum))
    return sorted(values)


def expand_expression(expression):
    parts = expression.split()
    if len(parts) != 5:
        raise ValueError("cron expression must have five fields")
    return {
        "minute": expand_field(parts[0], 0, 59),
        "hour": expand_field(parts[1], 0, 23),
        "day": expand_field(parts[2], 1, 31),
        "month": expand_field(parts[3], 1, 12),
        "weekday": expand_field(parts[4], 0, 6),
    }
