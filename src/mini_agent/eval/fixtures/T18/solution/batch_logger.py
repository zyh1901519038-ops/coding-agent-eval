"""Buffered logger that batches records to a sink."""


class BatchLogger:
    def __init__(self, sink, batch_size=3):
        self.sink = sink
        self.batch_size = batch_size
        self._buffer = []
        self._closed = False

    def log(self, message):
        if self._closed:
            raise RuntimeError("cannot log after close")
        self._buffer.append(message)
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def flush(self):
        pending = self._buffer
        self._buffer = []
        for message in pending:
            self.sink.write(message)

    def close(self):
        if self._closed:
            return
        self.flush()
        self._closed = True
