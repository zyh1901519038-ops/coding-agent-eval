"""Buffered logger that batches records to a sink."""


class BatchLogger:
    def __init__(self, sink, batch_size=3):
        self.sink = sink
        self.batch_size = batch_size
        self._buffer = []
        self._closed = False

    def log(self, message):
        self._buffer.append(message)
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def flush(self):
        for message in self._buffer:
            self.sink.write(message)

    def close(self):
        self._closed = True
        self.sink.write("[closed]")
