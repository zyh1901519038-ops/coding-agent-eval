"""Coupon and per-item discount rules."""


def apply_item_discounts(items, amount):
    for item in items:
        if item["discount"]:
            amount -= item["price"] * item["quantity"] * item["discount"]
    return round(amount, 2)


def apply_coupon(amount, coupon):
    if coupon is None:
        return amount
    kind, value = coupon
    if kind == "percent":
        return round(amount * (1 - value), 2)
    if kind == "fixed":
        return max(0.0, round(amount - value, 2))
    raise ValueError(f"unknown coupon kind: {kind}")
