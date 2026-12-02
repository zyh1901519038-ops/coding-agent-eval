"""Role based access control with inherited roles."""


def resolve_permission(role_tree, role, permission):
    allowed = False
    visited = set()

    def walk(name):
        nonlocal allowed
        if name in visited:
            return
        visited.add(name)
        node = role_tree[name]
        if permission in node.get("allow", ()):
            allowed = True
        for parent in node.get("parents", ()):
            walk(parent)

    walk(role)
    return allowed
