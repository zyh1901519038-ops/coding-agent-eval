"""Small SemVer parser and comparator."""

import re

_VERSION = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)


def parse_version(version):
    match = _VERSION.fullmatch(version)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    prerelease = ()
    if match.group(4):
        prerelease = tuple(
            int(part) if part.isdigit() else part for part in match.group(4).split(".")
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3)), prerelease


def _compare_prerelease(left, right):
    if not left and not right:
        return 0
    if not left:
        return 1
    if not right:
        return -1
    for a, b in zip(left, right, strict=False):
        if a == b:
            continue
        if isinstance(a, int) and isinstance(b, int):
            return (a > b) - (a < b)
        if isinstance(a, int):
            return -1
        if isinstance(b, int):
            return 1
        return (a > b) - (a < b)
    return (len(left) > len(right)) - (len(left) < len(right))


def compare_versions(left, right):
    a = parse_version(left)
    b = parse_version(right)
    for x, y in zip(a[:3], b[:3], strict=False):
        if x != y:
            return (x > y) - (x < y)
    return _compare_prerelease(a[3], b[3])
