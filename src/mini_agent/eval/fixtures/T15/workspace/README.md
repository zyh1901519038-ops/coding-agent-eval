# Event bus

A listener added during emit must not run until the next emit. Removing a
listener during emit must not skip other listeners in the same cycle. A handler
registered for both the exact event and a wildcard runs once per emit.
