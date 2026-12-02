"""Topological ordering for build steps."""

import heapq


def topological_sort(nodes, edges):
    graph = {node: [] for node in nodes}
    indegree = {node: 0 for node in nodes}
    for before, after in edges:
        if before not in graph or after not in graph:
            raise ValueError(f"unknown node in edge {(before, after)!r}")
        graph[before].append(after)
        indegree[after] += 1

    available = [node for node in nodes if indegree[node] == 0]
    heapq.heapify(available)
    order = []
    while available:
        node = heapq.heappop(available)
        order.append(node)
        for following in graph[node]:
            indegree[following] -= 1
            if indegree[following] == 0:
                heapq.heappush(available, following)
    if len(order) != len(nodes):
        cycle = sorted(node for node, degree in indegree.items() if degree > 0)
        raise ValueError(f"cycle detected among {cycle}")
    return order
