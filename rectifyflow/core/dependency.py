from __future__ import annotations

from collections import defaultdict, deque
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .plan import DependencyEdge


class DependencyError(ValueError):
    pass


def adjacency(node_ids: Iterable[str], edges: Iterable["DependencyEdge"]) -> dict[str, set[str]]:
    graph = {node_id: set() for node_id in node_ids}
    for edge in edges:
        if edge.source not in graph or edge.target not in graph:
            raise DependencyError(f"unknown edge endpoint: {edge.source}->{edge.target}")
        graph[edge.source].add(edge.target)
    return graph


def reverse_adjacency(node_ids: Iterable[str], edges: Iterable["DependencyEdge"]) -> dict[str, set[str]]:
    graph = {node_id: set() for node_id in node_ids}
    for edge in edges:
        if edge.source not in graph or edge.target not in graph:
            raise DependencyError(f"unknown edge endpoint: {edge.source}->{edge.target}")
        graph[edge.target].add(edge.source)
    return graph


def topological_order(node_ids: Iterable[str], edges: Iterable["DependencyEdge"]) -> list[str]:
    ids = list(node_ids)
    graph = adjacency(ids, edges)
    indegree = {node_id: 0 for node_id in ids}
    for children in graph.values():
        for child in children:
            indegree[child] += 1
    ready = deque(node_id for node_id in ids if indegree[node_id] == 0)
    result: list[str] = []
    while ready:
        node_id = ready.popleft()
        result.append(node_id)
        for child in graph[node_id]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(result) != len(ids):
        raise DependencyError("dependency graph contains a cycle")
    return result


def forward_closure(source: str, node_ids: Iterable[str], edges: Iterable["DependencyEdge"]) -> set[str]:
    graph = adjacency(node_ids, edges)
    if source not in graph:
        raise DependencyError(f"unknown source node: {source}")
    seen = {source}
    queue = deque([source])
    while queue:
        current = queue.popleft()
        for child in graph[current]:
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return seen


def backward_paths(source: str, target: str, node_ids: Iterable[str], edges: Iterable["DependencyEdge"]) -> list[list[str]]:
    ids = list(node_ids)
    graph = adjacency(ids, edges)
    if source not in graph or target not in graph:
        return []
    paths: list[list[str]] = []

    def visit(current: str, path: list[str]) -> None:
        if current == target:
            paths.append(path)
            return
        for child in graph[current]:
            if child not in path:
                visit(child, [*path, child])

    visit(source, [source])
    return paths


def descendants_by_source(node_ids: Iterable[str], edges: Iterable["DependencyEdge"]) -> dict[str, list[str]]:
    ids = list(node_ids)
    return {node_id: sorted(forward_closure(node_id, ids, edges)) for node_id in ids}
