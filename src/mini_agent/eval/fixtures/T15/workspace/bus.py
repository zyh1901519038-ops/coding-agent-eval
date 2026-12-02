"""Synchronous event bus with wildcard subscriptions."""


class EventBus:
    def __init__(self):
        self._handlers = {}

    def on(self, event, handler):
        self._handlers.setdefault(event, []).append(handler)

        def unsubscribe():
            self.off(event, handler)

        return unsubscribe

    def off(self, event, handler):
        try:
            self._handlers[event].remove(handler)
        except (KeyError, ValueError):
            pass

    def emit(self, event, payload):
        called = []
        for handler in self._handlers.get(event, []):
            handler(payload)
            called.append(handler)
        for pattern, handlers in self._handlers.items():
            if pattern.endswith("*") and event.startswith(pattern[:-1]):
                for handler in handlers:
                    handler(payload)
                    called.append(handler)
        return len(called)
