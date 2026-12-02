EXPECTED-ROUTE-ORDER: lower 'order' wins, longer prefix wins a tie, and '*' is always tried last.

## Incident 4812

Routes configured with order=10 still lose to the root route because the table is sorted by path. The catch-all never matches any path.
