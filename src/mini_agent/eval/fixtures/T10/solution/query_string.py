"""Encode and decode URL query strings."""

from urllib.parse import quote, unquote_plus


def encode_query(params):
    pairs = []
    for key, value in params.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            pairs.append(f"{quote(str(key), safe='')}={quote(str(item), safe='')}")
    return "&".join(pairs)


def decode_query(query):
    result = {}
    if not query:
        return result
    for pair in query.split("&"):
        if not pair:
            continue
        key, _, value = pair.partition("=")
        result.setdefault(unquote_plus(key), []).append(unquote_plus(value))
    return result
