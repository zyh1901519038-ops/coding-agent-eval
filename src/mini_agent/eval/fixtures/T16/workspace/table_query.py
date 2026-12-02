"""Filter and sort in-memory rows like a small SQL query."""

from row_utils import value_of


def apply_query(rows, filters=None, order_by=None):
    result = list(rows)
    for field, expected in (filters or {}).items():
        result = [row for row in result if value_of(row, field) == expected]
    if order_by is not None:
        field, descending = order_by
        result = sorted(result, key=lambda row: value_of(row, field), reverse=descending)
    return result
