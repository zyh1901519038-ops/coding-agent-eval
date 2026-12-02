"""Pagination helper used by the results API."""

from math import ceil


def paginate(items, page, page_size):
    """Return (page_items, total_pages) for a 1-based page number."""
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    start = page * page_size
    end = start + page_size
    total_pages = ceil(len(items) / page_size)
    return items[start:end], total_pages
