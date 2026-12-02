"""Tax policy."""

TAX_RATE = 0.08


def add_tax(amount):
    return round(amount * (1 + TAX_RATE), 2)
