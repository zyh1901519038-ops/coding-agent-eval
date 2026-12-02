from query_string import decode_query, encode_query


def test_space_is_percent_encoded():
    assert encode_query({"q": "hello world"}) == "q=hello%20world"


def test_utf8_is_decoded():
    assert decode_query("q=%E4%B8%AD%E6%96%87") == {"q": ["中文"]}


def test_repeated_keys_are_preserved():
    assert decode_query("tag=a&tag=b") == {"tag": ["a", "b"]}


def test_plus_decodes_to_space():
    assert decode_query("q=a+b") == {"q": ["a b"]}


def test_reserved_characters_are_escaped():
    assert encode_query({"q": "a&b=c"}) == "q=a%26b%3Dc"


def test_blank_values_are_preserved():
    assert decode_query("a=&b=1") == {"a": [""], "b": ["1"]}
