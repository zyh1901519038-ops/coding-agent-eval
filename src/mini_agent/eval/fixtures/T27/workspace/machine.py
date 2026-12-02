"""Minimal ticket state machine."""


class InvalidTransition(ValueError):
    """The requested transition is not allowed from the current state."""


class StateMachine:
    TRANSITIONS = {
        "draft": {"submitted"},
        "submitted": {"approved", "rejected"},
        "approved": {"archived"},
    }

    def __init__(self, initial="draft"):
        self.state = initial
        self.history = [initial]

    def can(self, target):
        return target in self.TRANSITIONS.get(self.state, set())

    def transition(self, target):
        self.state = target
        self.history.append(target)
        return self.state
