EXPECTED-DENY-OVERRIDE: a deny anywhere in the inherited role graph overrides every allow. Inheritance cycles are configuration errors.

## Access review

Support agents inherited 'billing:refund' from a parent role but one team added an explicit deny; the deny was ignored and refunds were processed.
