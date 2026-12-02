"""Double-entry ledger posting."""


def post_entries(entries):
    balances = {}
    for entry in entries:
        account = entry["account"]
        balances[account] = balances.get(account, 0.0) + entry["amount"]
    return balances


def is_balanced(entries):
    return abs(sum(entry["amount"] for entry in entries)) < 0.005
