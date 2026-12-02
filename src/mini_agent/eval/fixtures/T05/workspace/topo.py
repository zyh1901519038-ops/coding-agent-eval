"""Topological ordering for build steps."""


def topological_sort(nodes, edges):
    graph = {node: [] for node in nodes}
    indegree = {node: 0 for node in nodes}
    for before, after in edges:
        graph[before].append(after)
        indegree[after] += 1

    available = [node for node in nodes if indegree[node] == 0]
    order = []
    while available:
        node = available.pop()
        order.append(node)
        for following in graph[node]:
            indegree[following] -= 1
            if indegree[following] == 0:
                available.append(following)
    return order
