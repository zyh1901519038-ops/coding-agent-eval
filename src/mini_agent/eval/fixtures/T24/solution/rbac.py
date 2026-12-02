"""Role based access control with inherited roles."""


def resolve_permission(role_tree, role, permission):
    allowed = False
    denied = False
    stack = []

    def walk(name):
        nonlocal allowed, denied
        if name in stack:
            cycle = " -> ".join((*stack, name))
            raise ValueError(f"role inheritance cycle: {cycle}")
        if name not in role_tree:
            raise KeyError(name)
        node = role_tree[name]
        if permission in node.get("deny", ()):
            denied = True
        if permission in node.get("allow", ()):
            allowed = True
        stack.append(name)
        for parent in node.get("parents", ()):
            walk(parent)
        stack.pop()

    walk(role)
    return allowed and not denied
