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
        targets = []
        seen = set()
        candidates = list(self._handlers.get(event, ()))
        for pattern, handlers in list(self._handlers.items()):
            if pattern.endswith("*") and event.startswith(pattern[:-1]):
                candidates.extend(handlers)
        for handler in candidates:
            marker = id(handler)
            if marker in seen:
                continue
            seen.add(marker)
            targets.append(handler)
        for handler in targets:
            handler(payload)
        return len(targets)
