"""Filter and sort in-memory rows like a small SQL query."""

from row_utils import is_null, value_of


def _matches(row, field, expected):
    actual = value_of(row, field)
    if isinstance(expected, (list, tuple, set)):
        return actual in expected
    return actual == expected


def apply_query(rows, filters=None, order_by=None):
    result = list(rows)
    for field, expected in (filters or {}).items():
        result = [row for row in result if _matches(row, field, expected)]
    if order_by is not None:
        field, descending = order_by
        present = [row for row in result if not is_null(value_of(row, field))]
        missing = [row for row in result if is_null(value_of(row, field))]
        present.sort(key=lambda row: value_of(row, field), reverse=descending)
        result = present + missing
    return result
