import pytest
from csv_reader import parse_csv_line


def test_quoted_comma_stays_in_one_field():
    assert parse_csv_line('"a,b",c') == ["a,b", "c"]


def test_doubled_quotes_are_unescaped():
    assert parse_csv_line('"He said ""hi""",x') == ['He said "hi"', "x"]


def test_quoted_empty_field_is_preserved():
    assert parse_csv_line('"",a') == ["", "a"]


def test_unterminated_quote_is_rejected():
    with pytest.raises(ValueError):
        parse_csv_line('"abc')


def test_trailing_empty_fields_are_preserved():
    assert parse_csv_line('a,"",') == ["a", "", ""]
