"""Recursive JSON configuration merge."""


def deep_merge(base, override, acc={}):
    acc.update(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(acc.get(key), dict):
            acc[key] = deep_merge(acc[key], value)
        else:
            acc[key] = value
    return acc
