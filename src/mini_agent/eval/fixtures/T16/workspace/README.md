# Table query semantics

Filters accept a scalar (equality), a list/tuple/set (IN) or None (matches a
missing key as well as an explicit null). NULLs sort last in both directions.
