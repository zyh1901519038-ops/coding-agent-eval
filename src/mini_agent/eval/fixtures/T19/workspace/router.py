"""Compile a deterministic route table for the HTTP gateway."""


def route_priority(route):
    return route["path"]


def compile_routes(routes):
    ordered = sorted(routes, key=route_priority)

    def dispatch(path):
        for route in ordered:
            if path.startswith(route["path"]):
                return route["name"]
        return "404"

    return dispatch
