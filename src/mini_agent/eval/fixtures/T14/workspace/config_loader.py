"""Merge default, file and environment configuration."""

from defaults import DEFAULTS


def load_config(file_values, env_values):
    merged = dict(DEFAULTS)
    for key, value in env_values.items():
        merged[key.lower()] = value
    for key, value in file_values.items():
        merged[key.lower()] = value
    return merged
