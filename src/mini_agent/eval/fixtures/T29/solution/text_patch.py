"""Apply an exact text replacement to generated files."""


class PatchError(ValueError):
    """The patch did not match the document exactly."""


def _count_non_overlapping(text, old):
    count = 0
    start = 0
    while True:
        index = text.find(old, start)
        if index < 0:
            return count
        count += 1
        start = index + len(old)


def apply_patch(text, old, new, expected=1):
    if not isinstance(text, str) or not isinstance(old, str) or not isinstance(new, str):
        raise TypeError("text, old and new must be strings")
    if not old:
        raise ValueError("old text must not be empty")
    if expected < 1:
        raise ValueError("expected must be positive")
    found = _count_non_overlapping(text, old)
    if found != expected:
        raise PatchError(f"expected {expected} occurrences of old text, found {found}")
    return text.replace(old, new)
