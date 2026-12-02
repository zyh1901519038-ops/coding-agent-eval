EXPECTED-LEDGER-CENTS: convert each amount to integer cents with ROUND_HALF_UP, accumulate integers, and treat a ledger as balanced only when the rounded sum is exactly zero.

## Reconciliation

Three entries 0.10, 0.20 and -0.30 should net to zero cents, but the float accumulator reports a tiny non-zero balance every night.
