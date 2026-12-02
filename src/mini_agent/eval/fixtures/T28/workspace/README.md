# KV store

Keys are non-empty strings. Every mutation is atomic: write and fsync a
temporary file, then os.replace it. A failed replace leaves the previous file
and in-memory value intact. Corrupt JSON raises ValueError.
