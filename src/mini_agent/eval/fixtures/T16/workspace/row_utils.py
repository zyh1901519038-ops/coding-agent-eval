"""Row access helpers."""


def value_of(row, field):
    return row.get(field)


def is_null(value):
    return value is None
