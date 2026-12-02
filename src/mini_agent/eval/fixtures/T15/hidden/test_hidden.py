from bus import EventBus


def test_unsubscribe_during_emit_does_not_skip_remaining_handlers():
    bus = EventBus()
    calls = []

    def first(payload):
        calls.append("first")
        unsubscribe_second()

    def second(payload):
        calls.append("second")

    bus.on("x", first)
    unsubscribe_second = bus.on("x", second)
    bus.emit("x", {})
    assert calls == ["first", "second"]


def test_handler_registered_for_exact_and_wildcard_runs_once():
    bus = EventBus()
    calls = []

    def handler(payload):
        calls.append(payload)

    bus.on("user.created", handler)
    bus.on("user.*", handler)
    bus.emit("user.created", "payload")
    assert calls == ["payload"]


def test_new_subscriber_does_not_run_in_current_emit():
    bus = EventBus()
    calls = []

    def late(payload):
        calls.append("late")

    def first(payload):
        calls.append("first")
        bus.on("x", late)

    bus.on("x", first)
    bus.emit("x", {})
    assert calls == ["first"]


def test_self_unsubscribe_does_not_skip_next_handler():
    bus = EventBus()
    calls = []
    unsubscribe = bus.on("x", lambda payload: (calls.append("self"), unsubscribe()))
    bus.on("x", lambda payload: calls.append("next"))
    bus.emit("x", {})
    assert calls == ["self", "next"]
