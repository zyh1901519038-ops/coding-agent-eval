EXPECTED-LOOP-SCOPE: every iteration renders with a child scope; an inner loop must not clobber the outer loop variable.

## Email rendering

Nested order tables only print the last row because the inner loop shares the outer loop variable. The outer variable is also destroyed after the loop ends.
