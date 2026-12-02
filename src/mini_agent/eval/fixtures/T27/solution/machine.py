"""Minimal ticket state machine."""


class InvalidTransition(ValueError):
    """The requested transition is not allowed from the current state."""


class StateMachine:
    TRANSITIONS = {
        "draft": {"submitted"},
        "submitted": {"approved", "rejected"},
        "approved": {"archived"},
    }

    ALL_STATES = set(TRANSITIONS) | {
        target for targets in TRANSITIONS.values() for target in targets
    }

    def __init__(self, initial="draft"):
        if initial not in self.ALL_STATES:
            raise ValueError(f"unknown state: {initial}")
        self.state = initial
        self.history = [initial]

    def can(self, target):
        return target in self.TRANSITIONS.get(self.state, set())

    def transition(self, target):
        if target not in self.ALL_STATES:
            raise ValueError(f"unknown state: {target}")
        if not self.can(target):
            raise InvalidTransition(f"cannot move from {self.state} to {target}")
        self.state = target
        self.history.append(target)
        return self.state
