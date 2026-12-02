EXPECTED-CACHE-GLOB: wildcard patterns use standard glob semantics; a pattern without '*' or '?' removes only that exact key.

## Cache incident

After a profile rename, 'user:*:profile' keys stayed cached for an hour and served stale avatars.
