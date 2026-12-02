"""Pagination helper used by the results API."""

from math import ceil


def paginate(items, page, page_size):
    """Return (page_items, total_pages) for a 1-based page number."""
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if page < 1:
        raise ValueError("page must be at least 1")
    total_pages = ceil(len(items) / page_size) if items else 0
    start = (page - 1) * page_size
    return items[start : start + page_size], total_pages
