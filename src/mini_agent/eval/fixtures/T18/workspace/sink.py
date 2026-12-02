"""In-memory sink used by examples and tests."""


class ListSink:
    def __init__(self):
        self.records = []

    def write(self, message):
        self.records.append(message)
