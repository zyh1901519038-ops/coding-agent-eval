# Batch logger

flush() writes buffered records once and clears. close() flushes and is
idempotent. log() after close raises RuntimeError.
