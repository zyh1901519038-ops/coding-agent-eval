"""Double-entry ledger posting."""

from decimal import ROUND_HALF_UP, Decimal


def _to_cents(amount):
    value = Decimal(str(amount)) * 100
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def post_entries(entries):
    balances = {}
    for entry in entries:
        account = entry["account"]
        balances[account] = balances.get(account, 0) + _to_cents(entry["amount"])
    return balances


def is_balanced(entries):
    return sum(_to_cents(entry["amount"]) for entry in entries) == 0
