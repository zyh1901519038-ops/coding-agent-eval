"""Apply an exact text replacement to generated files."""


class PatchError(ValueError):
    """The patch did not match the document exactly."""


def apply_patch(text, old, new, expected=1):
    if expected < 1:
        raise ValueError("expected must be positive")
    return text.replace(old, new)
