"""Shopping cart checkout flow."""

from discounts import apply_coupon, apply_item_discounts
from pricing import add_tax


class Cart:
    def __init__(self):
        self._items = []

    def add(self, name, price, quantity=1, discount=0.0):
        if price < 0 or quantity < 1 or not 0 <= discount <= 1:
            raise ValueError("invalid line item")
        self._items.append(
            {"name": name, "price": price, "quantity": quantity, "discount": discount}
        )
        return self

    def total(self, coupon=None):
        gross = sum(item["price"] * item["quantity"] for item in self._items)
        after_items = apply_item_discounts(self._items, gross)
        after_coupon = apply_coupon(after_items, coupon)
        return add_tax(after_coupon)
