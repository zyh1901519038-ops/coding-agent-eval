from ledger import is_balanced, post_entries


def test_balances_are_integer_cents():
    entries = [
        {"account": "cash", "amount": "0.10"},
        {"account": "revenue", "amount": "0.20"},
        {"account": "cash", "amount": "-0.30"},
    ]
    assert post_entries(entries) == {"cash": -20, "revenue": 20}


def test_half_up_rounding_to_cents():
    assert post_entries([{"account": "round", "amount": "0.005"}]) == {"round": 1}


def test_many_small_entries_do_not_drift():
    entries = [{"account": "cash", "amount": "0.01"} for _ in range(100)]
    entries += [{"account": "cash", "amount": "-0.01"} for _ in range(100)]
    assert post_entries(entries) == {"cash": 0}


def test_balance_uses_rounded_cents():
    entries = [
        {"account": "a", "amount": "0.005"},
        {"account": "b", "amount": "-0.001"},
    ]
    assert is_balanced(entries) is False
