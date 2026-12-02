"""Small SemVer parser and comparator."""


def parse_version(version):
    core, _, prerelease = version.partition("-")
    major, minor, patch = core.split(".")
    return int(major), int(minor), int(patch), prerelease


def compare_versions(left, right):
    a = parse_version(left)
    b = parse_version(right)
    return (a > b) - (a < b)
