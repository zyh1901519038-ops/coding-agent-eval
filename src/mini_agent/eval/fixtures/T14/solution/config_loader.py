"""Merge default, file and environment configuration."""

from defaults import DEFAULTS


def _coerce(value, default):
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return str(value)


def load_config(file_values, env_values):
    merged = dict(DEFAULTS)
    for source in (file_values, env_values):
        for key, value in source.items():
            normalized = key.strip().lower()
            if normalized not in DEFAULTS:
                continue
            merged[normalized] = _coerce(value, DEFAULTS[normalized])
    return merged
