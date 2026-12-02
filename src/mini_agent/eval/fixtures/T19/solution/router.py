"""Compile a deterministic route table for the HTTP gateway."""


def route_priority(route):
    order = route.get("order", 100)
    if route["path"] == "*":
        return (1, order, 0)
    return (0, order, -len(route["path"]))


def compile_routes(routes):
    ordered = sorted(routes, key=route_priority)

    def dispatch(path):
        for route in ordered:
            if route["path"] == "*" or path.startswith(route["path"]):
                return route["name"]
        return "404"

    return dispatch
