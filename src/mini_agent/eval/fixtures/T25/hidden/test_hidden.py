from password import validate_password


def test_valid_password_and_missing_uppercase():
    assert validate_password("Abcdefg1!x") is True
    assert validate_password("abcdefgh1!") is False


def test_missing_special_character():
    assert validate_password("Zyxwvut9@q") is True
    assert validate_password("Abcdefgh1x") is False


def test_whitespace_is_rejected():
    assert validate_password("Abcdefg1!x") is True
    assert validate_password("Abcdefg1! x") is False


def test_short_password_is_rejected():
    assert validate_password("Abcdef1!x") is False
