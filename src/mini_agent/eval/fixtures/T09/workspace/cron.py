"""Expand five-field cron expressions into concrete values."""


def expand_field(field, minimum, maximum):
    if field == "*":
        return list(range(minimum, maximum + 1))
    return [int(field)]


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
