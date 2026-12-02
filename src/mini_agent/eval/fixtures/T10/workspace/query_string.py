"""Encode and decode URL query strings."""


def encode_query(params):
    return "&".join(f"{key}={value}" for key, value in params.items())


def decode_query(query):
    result = {}
    for pair in query.split("&"):
        if not pair:
            continue
        key, _, value = pair.partition("=")
        result[key] = value
    return result
