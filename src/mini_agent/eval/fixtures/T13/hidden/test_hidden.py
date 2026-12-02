from cart import Cart


def test_percent_coupon_applies_after_item_discount():
    cart = Cart().add("lamp", 100.0, discount=0.10)
    assert cart.total(("percent", 0.20)) == 77.76


def test_item_discount_respects_quantity():
    cart = Cart().add("cable", 50.0, quantity=2, discount=0.10)
    assert cart.total() == 97.20


def test_multiple_items_and_percent_coupon():
    cart = Cart().add("a", 100.0, discount=0.10).add("b", 50.0)
    assert cart.total(("percent", 0.10)) == 136.08


def test_fixed_coupon_with_quantity_discount():
    cart = Cart().add("desk", 50.0, quantity=2, discount=0.10)
    assert cart.total(("fixed", 15.0)) == 81.00
