"""Password policy used during registration."""

SPECIAL_CHARACTERS = set("!@#$%^&*()-_=+")


def validate_password(password):
    if not isinstance(password, str):
        raise TypeError("password must be a string")
    if len(password) < 10:
        return False
    if any(char.isspace() for char in password):
        return False
    return (
        any(char.islower() for char in password)
        and any(char.isupper() for char in password)
        and any(char.isdigit() for char in password)
        and any(char in SPECIAL_CHARACTERS for char in password)
    )
