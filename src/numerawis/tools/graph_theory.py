"""High-level graph-theory operations for Numerawis.

This module provides a coherent graph-theory interface backed by
plain Python data structures.  No external graph library is required;
all algorithms are implemented directly.

Graphs are represented as adjacency lists with explicit node and edge
sets.  Both directed and undirected graphs are supported.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from numerawis.models.errors import ModelValidationError


class GraphTheoryTool:
    """Reasoning-oriented interface for graph-theoretic computation."""

    name = "graph_theory"

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_adjacency(
        nodes: list[str | int],
        edges: list[list[str | int]],
        *,
        directed: bool = False,
    ) -> dict[str | int, set[str | int]]:
        """Return an adjacency-set mapping from an edge list."""
        adj: dict[str | int, set[str | int]] = {
            n: set() for n in nodes
        }
        for edge in edges:
            if len(edge) != 2:
                raise ModelValidationError(
                    "Each edge must be a 2-element list [u, v]."
                )
            u, v = edge[0], edge[1]
            if u not in adj:
                adj[u] = set()
            if v not in adj:
                adj[v] = set()
            adj[u].add(v)
            if not directed:
                adj[v].add(u)
        return adj

    # ------------------------------------------------------------------
    # Core algorithms
    # ------------------------------------------------------------------

    def shortest_path(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
        source: str | int,
        target: str | int,
        *,
        directed: bool = False,
        weighted: bool = False,
        weights: dict[str | int, dict[str | int, float]] | None = None,
    ) -> dict[str, Any]:
        """Find the shortest path between two nodes using BFS (unweighted)
        or Dijkstra's algorithm (weighted).

        Parameters
        ----------
        nodes: list of node labels.
        edges: list of [u, v] pairs.
        source: starting node.
        target: destination node.
        directed: whether the graph is directed.
        weighted: whether to use edge weights.
        weights: adjacency map of edge weights; e.g. ``{"A": {"B": 2.0}}``.

        Returns
        -------
        dict with ``path``, ``length``, and ``exists`` fields.
        """
        self._validate_nodes([source, target], nodes)

        if weighted and weights:
            return self._dijkstra(
                nodes, edges, source, target,
                directed=directed, weights=weights,
            )

        adj = self._build_adjacency(nodes, edges, directed=directed)
        return self._bfs(adj, source, target)

    def all_pairs_shortest_paths(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
        *,
        directed: bool = False,
    ) -> dict[str, Any]:
        """Compute shortest-path distances between all pairs using BFS.

        Returns
        -------
        dict with ``distances`` mapping and ``diameter``.
        """
        adj = self._build_adjacency(nodes, edges, directed=directed)
        all_nodes = list(adj.keys())
        distances: dict[str | int, dict[str | int, float]] = {}

        for src in all_nodes:
            dist = {n: float("inf") for n in all_nodes}
            dist[src] = 0
            queue = deque([src])
            while queue:
                current = queue.popleft()
                for neighbor in adj.get(current, set()):
                    if dist[neighbor] == float("inf"):
                        dist[neighbor] = dist[current] + 1
                        queue.append(neighbor)
            distances[src] = dist

        finite = [
            d for row in distances.values() for d in row.values()
            if d < float("inf")
        ]
        diameter = max(finite) if finite else 0

        return self._result(
            result={"distances": distances, "diameter": diameter},
            method="bfs_all_pairs",
            precision="exact",
        )

    def minimum_spanning_tree(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
        edge_weights: dict[str | int, dict[str | int, float]],
    ) -> dict[str, Any]:
        """Find the MST using Kruskal's algorithm with union-find.

        Parameters
        ----------
        nodes: list of node labels.
        edges: list of [u, v] pairs.
        edge_weights: weight lookup ``{u: {v: w}}``.

        Returns
        -------
        dict with ``mst_edges`` and ``total_weight``.
        """
        # Build edge list with weights
        weighted_edges: list[tuple[float, str | int, str | int]] = []
        seen: set[tuple[str | int, str | int]] = set()
        for u, v in edges:
            key = (u, v) if (u, v) in edge_weights or (v, u) not in edge_weights else (v, u)
            w = edge_weights.get(u, {}).get(v, edge_weights.get(v, {}).get(u, 0.0))
            edge_pair = (min(u, v, key=str), max(u, v, key=str))
            if edge_pair not in seen:
                seen.add(edge_pair)
                weighted_edges.append((w, u, v))

        weighted_edges.sort()

        parent: dict[str | int, str | int] = {n: n for n in nodes}
        rank: dict[str | int, int] = {n: 0 for n in nodes}

        def find(x: str | int) -> str | int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: str | int, y: str | int) -> bool:
            rx, ry = find(x), find(y)
            if rx == ry:
                return False
            if rank[rx] < rank[ry]:
                rx, ry = ry, rx
            parent[ry] = rx
            if rank[rx] == rank[ry]:
                rank[rx] += 1
            return True

        mst_edges: list[dict[str, Any]] = []
        total_weight = 0.0

        for w, u, v in weighted_edges:
            if union(u, v):
                mst_edges.append({"from": u, "to": v, "weight": w})
                total_weight += w

        return self._result(
            result={
                "mst_edges": mst_edges,
                "total_weight": total_weight,
                "edge_count": len(mst_edges),
            },
            method="kruskal",
            precision="exact",
        )

    def maximum_flow(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
        capacities: dict[str | int, dict[str | int, float]],
        source: str | int,
        sink: str | int,
    ) -> dict[str, Any]:
        """Compute maximum flow using the Edmonds-Karp algorithm (BFS-based
        Ford-Fulkerson).

        Parameters
        ----------
        nodes: list of node labels.
        edges: list of [u, v] pairs.
        capacities: ``{u: {v: capacity}}``.
        source: source node.
        sink: sink node.

        Returns
        -------
        dict with ``max_flow``, ``flow_edges``, and ``cut``.
        """
        self._validate_nodes([source, sink], nodes)

        # Build capacity and residual
        cap: dict[str | int, dict[str | int, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for u, v in edges:
            c = capacities.get(u, {}).get(v, 0.0)
            cap[u][v] += c

        residual: dict[str | int, dict[str | int, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for u in cap:
            for v in cap[u]:
                residual[u][v] = cap[u][v]

        flow_value = 0.0
        all_nodes_set = set(nodes)

        while True:
            parent: dict[str | int, str | int | None] = {
                n: None for n in all_nodes_set
            }
            parent[source] = source
            queue: deque[str | int] = deque([source])
            while queue and parent[sink] is None:
                current = queue.popleft()
                for neighbor in all_nodes_set:
                    if (
                        parent[neighbor] is None
                        and residual[current][neighbor] > 0
                    ):
                        parent[neighbor] = current
                        queue.append(neighbor)
            if parent[sink] is None:
                break

            path_cap = float("inf")
            v: str | int = sink
            while v != source:
                u = parent[v]
                assert u is not None
                path_cap = min(path_cap, residual[u][v])
                v = u

            v = sink
            while v != source:
                u = parent[v]
                assert u is not None
                residual[u][v] -= path_cap
                residual[v][u] += path_cap
                v = u

            flow_value += path_cap

        # Extract flow edges
        flow_edges: list[dict[str, Any]] = []
        for u in cap:
            for v in cap[u]:
                fwd = cap[u][v] - residual[u][v]
                if fwd > 0:
                    flow_edges.append({
                        "from": u,
                        "to": v,
                        "flow": fwd,
                        "capacity": cap[u][v],
                    })

        return self._result(
            result={
                "max_flow": flow_value,
                "flow_edges": flow_edges,
            },
            method="edmonds_karp",
            precision="exact",
        )

    def connected_components(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
        *,
        directed: bool = False,
    ) -> dict[str, Any]:
        """Find connected (or weakly connected) components.

        Returns
        -------
        dict with ``components`` (list of lists) and ``count``.
        """
        adj = self._build_adjacency(nodes, edges, directed=directed)
        visited: set[str | int] = set()
        components: list[list[str | int]] = []

        for node in adj:
            if node not in visited:
                component: list[str | int] = []
                stack: list[str | int] = [node]
                while stack:
                    current = stack.pop()
                    if current in visited:
                        continue
                    visited.add(current)
                    component.append(current)
                    for neighbor in adj.get(current, set()):
                        if neighbor not in visited:
                            stack.append(neighbor)
                components.append(sorted(component, key=str))

        return self._result(
            result={"components": components, "count": len(components)},
            method="dfs",
            precision="exact",
        )

    def strongly_connected_components(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
    ) -> dict[str, Any]:
        """Find strongly connected components using Tarjan's algorithm.

        Returns
        -------
        dict with ``components`` and ``count``.
        """
        adj = self._build_adjacency(nodes, edges, directed=True)
        index_counter = [0]
        stack: list[str | int] = []
        lowlink: dict[str | int, int] = {}
        index: dict[str | int, int] = {}
        on_stack: set[str | int] = set()
        result_scc: list[list[str | int]] = []

        def strongconnect(v: str | int) -> None:
            index[v] = index_counter[0]
            lowlink[v] = index_counter[0]
            index_counter[0] += 1
            stack.append(v)
            on_stack.add(v)

            for w in adj.get(v, set()):
                if w not in index:
                    strongconnect(w)
                    lowlink[v] = min(lowlink[v], lowlink[w])
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], index[w])

            if lowlink[v] == index[v]:
                component: list[str | int] = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    component.append(w)
                    if w == v:
                        break
                result_scc.append(sorted(component, key=str))

        for node in adj:
            if node not in index:
                strongconnect(node)

        return self._result(
            result={
                "components": result_scc,
                "count": len(result_scc),
            },
            method="tarjan",
            precision="exact",
        )

    def topological_sort(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
    ) -> dict[str, Any]:
        """Return a topological ordering using Kahn's algorithm.

        Raises ``ModelValidationError`` if the graph contains a cycle.

        Returns
        -------
        dict with ``ordering`` list.
        """
        adj = self._build_adjacency(nodes, edges, directed=True)
        in_degree: dict[str | int, int] = {n: 0 for n in adj}
        for u in adj:
            for v in adj[u]:
                in_degree[v] = in_degree.get(v, 0) + 1

        queue: deque[str | int] = deque(
            sorted(
                [n for n, d in in_degree.items() if d == 0],
                key=str,
            )
        )
        ordering: list[str | int] = []

        while queue:
            node = queue.popleft()
            ordering.append(node)
            for neighbor in sorted(adj.get(node, set()), key=str):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(ordering) != len(adj):
            raise ModelValidationError(
                "Graph contains a cycle; topological sort is not possible."
            )

        return self._result(
            result={"ordering": ordering},
            method="kahns_algorithm",
            precision="exact",
        )

    def is_bipartite(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
    ) -> dict[str, Any]:
        """Check whether the graph is bipartite using BFS 2-coloring.

        Returns
        -------
        dict with ``bipartite`` (bool) and ``coloring`` if bipartite.
        """
        adj = self._build_adjacency(nodes, edges, directed=False)
        color: dict[str | int, int] = {}

        for start in adj:
            if start in color:
                continue
            color[start] = 0
            queue: deque[str | int] = deque([start])
            while queue:
                node = queue.popleft()
                for neighbor in adj.get(node, set()):
                    if neighbor not in color:
                        color[neighbor] = 1 - color[node]
                        queue.append(neighbor)
                    elif color[neighbor] == color[node]:
                        return self._result(
                            result={"bipartite": False},
                            method="bfs_2coloring",
                            precision="exact",
                        )

        partition_a = sorted(
            [n for n, c in color.items() if c == 0], key=str
        )
        partition_b = sorted(
            [n for n, c in color.items() if c == 1], key=str
        )

        return self._result(
            result={
                "bipartite": True,
                "partition_a": partition_a,
                "partition_b": partition_b,
            },
            method="bfs_2coloring",
            precision="exact",
        )

    def graph_coloring(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
        *,
        max_colors: int = 10,
    ) -> dict[str, Any]:
        """Find a greedy graph coloring.

        Uses the greedy sequential coloring algorithm.  This does not
        guarantee the chromatic number but provides a valid coloring.

        Returns
        -------
        dict with ``coloring`` (dict node→color) and ``num_colors``.
        """
        adj = self._build_adjacency(nodes, edges, directed=False)
        sorted_nodes = sorted(adj.keys(), key=str)
        coloring: dict[str | int, int] = {}

        for node in sorted_nodes:
            used = {
                coloring[neighbor]
                for neighbor in adj.get(node, set())
                if neighbor in coloring
            }
            color = 0
            while color in used:
                color += 1
                if color >= max_colors:
                    raise ModelValidationError(
                        f"Could not color graph with {max_colors} colors."
                    )
            coloring[node] = color

        num_colors = max(coloring.values()) + 1 if coloring else 0

        return self._result(
            result={"coloring": coloring, "num_colors": num_colors},
            method="greedy_sequential",
            precision="exact",
        )

    def centrality_degree(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
        *,
        directed: bool = False,
    ) -> dict[str, Any]:
        """Compute degree centrality for every node.

        Returns
        -------
        dict with ``centrality`` mapping and ``max_node``.
        """
        adj = self._build_adjacency(nodes, edges, directed=directed)
        n = len(adj)
        centrality: dict[str | int, float] = {}

        for node in adj:
            centrality[node] = len(adj[node]) / (n - 1) if n > 1 else 0.0

        max_node = max(centrality, key=lambda k: centrality[k]) if centrality else None

        return self._result(
            result={"centrality": centrality, "max_node": max_node},
            method="degree_centrality",
            precision="approximate",
        )

    def is_tree(
        self,
        nodes: list[str | int],
        edges: list[list[str | int]],
        *,
        directed: bool = False,
    ) -> dict[str, Any]:
        """Check whether the graph is a tree.

        An undirected graph is a tree iff it is connected and has exactly
        ``n - 1`` edges.

        Returns
        -------
        dict with ``is_tree`` (bool).
        """
        n = len(nodes)
        m = len(edges)
        is_acyclic_edge_count = (m == n - 1)

        if not is_acyclic_edge_count:
            return self._result(
                result={"is_tree": False, "reason": "edge_count"},
                method="tree_check",
                precision="exact",
            )

        comp_result = self.connected_components(nodes, edges, directed=directed)
        is_connected = comp_result["result"]["count"] == 1

        return self._result(
            result={
                "is_tree": is_connected,
                "reason": (
                    "connected" if is_connected else "disconnected"
                ),
            },
            method="tree_check",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_nodes(
        required: list[str | int],
        available: list[str | int],
    ) -> None:
        avail_set = set(available)
        for node in required:
            if node not in avail_set:
                raise ModelValidationError(
                    f"Node {node!r} is not in the node list."
                )

    @staticmethod
    def _bfs(
        adj: dict[str | int, set[str | int]],
        source: str | int,
        target: str | int,
    ) -> dict[str, Any]:
        """BFS shortest path in an unweighted graph."""
        if source == target:
            return {
                "status": "success",
                "result": {"path": [source], "length": 0, "exists": True},
                "method": "bfs",
                "precision": "exact",
                "error_estimate": None,
                "assumptions": [],
                "warnings": [],
                "verification": {},
            }

        visited: set[str | int] = {source}
        parent: dict[str | int, str | int | None] = {source: None}
        queue: deque[str | int] = deque([source])

        while queue:
            current = queue.popleft()
            for neighbor in adj.get(current, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = current
                    if neighbor == target:
                        path: list[str | int] = []
                        node: str | int | None = target
                        while node is not None:
                            path.append(node)
                            node = parent[node]
                        path.reverse()
                        return {
                            "status": "success",
                            "result": {
                                "path": path,
                                "length": len(path) - 1,
                                "exists": True,
                            },
                            "method": "bfs",
                            "precision": "exact",
                            "error_estimate": None,
                            "assumptions": [],
                            "warnings": [],
                            "verification": {},
                        }
                    queue.append(neighbor)

        return {
            "status": "success",
            "result": {"path": [], "length": -1, "exists": False},
            "method": "bfs",
            "precision": "exact",
            "error_estimate": None,
            "assumptions": [],
            "warnings": [],
            "verification": {},
        }

    @staticmethod
    def _dijkstra(
        nodes: list[str | int],
        edges: list[list[str | int]],
        source: str | int,
        target: str | int,
        *,
        directed: bool = False,
        weights: dict[str | int, dict[str | int, float]],
    ) -> dict[str, Any]:
        """Dijkstra's algorithm for weighted shortest path."""
        import heapq

        adj_w: dict[str | int, list[tuple[str | int, float]]] = defaultdict(list)
        for edge in edges:
            u, v = edge[0], edge[1]
            w = weights.get(u, {}).get(v, weights.get(v, {}).get(u, 0.0))
            adj_w[u].append((v, w))
            if not directed:
                adj_w[v].append((u, w))

        dist: dict[str | int, float] = {n: float("inf") for n in nodes}
        dist[source] = 0.0
        prev: dict[str | int, str | int | None] = {n: None for n in nodes}
        heap: list[tuple[float, str | int]] = [(0.0, source)]

        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            if u == target:
                break
            for v, w in adj_w.get(u, []):
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))

        if dist[target] == float("inf"):
            return {
                "status": "success",
                "result": {"path": [], "length": -1, "exists": False},
                "method": "dijkstra",
                "precision": "exact",
                "error_estimate": None,
                "assumptions": [],
                "warnings": [],
                "verification": {},
            }

        path: list[str | int] = []
        node: str | int | None = target
        while node is not None:
            path.append(node)
            node = prev[node]
        path.reverse()

        return {
            "status": "success",
            "result": {
                "path": path,
                "length": dist[target],
                "exists": True,
            },
            "method": "dijkstra",
            "precision": "exact",
            "error_estimate": None,
            "assumptions": [],
            "warnings": [],
            "verification": {},
        }

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str,
        error_estimate: Any = None,
        assumptions: list[str] | None = None,
        warnings: list[str] | None = None,
        verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Construct the standard Numerawis result envelope."""
        return {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "verification": verification or {},
        }


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------


_default_tool: GraphTheoryTool | None = None


def get_graph_theory_tool() -> GraphTheoryTool:
    """Return the lazily initialized default graph-theory tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = GraphTheoryTool()
    return _default_tool


def shortest_path(
    nodes: list[str | int],
    edges: list[list[str | int]],
    source: str | int,
    target: str | int,
    *,
    directed: bool = False,
    weighted: bool = False,
    weights: dict[str | int, dict[str | int, float]] | None = None,
) -> dict[str, Any]:
    """Find the shortest path between two nodes."""
    return get_graph_theory_tool().shortest_path(
        nodes, edges, source, target,
        directed=directed, weighted=weighted, weights=weights,
    )


def all_pairs_shortest_paths(
    nodes: list[str | int],
    edges: list[list[str | int]],
    *,
    directed: bool = False,
) -> dict[str, Any]:
    """Compute all-pairs shortest-path distances."""
    return get_graph_theory_tool().all_pairs_shortest_paths(
        nodes, edges, directed=directed,
    )


def minimum_spanning_tree(
    nodes: list[str | int],
    edges: list[list[str | int]],
    edge_weights: dict[str | int, dict[str | int, float]],
) -> dict[str, Any]:
    """Find the minimum spanning tree using Kruskal's algorithm."""
    return get_graph_theory_tool().minimum_spanning_tree(
        nodes, edges, edge_weights,
    )


def maximum_flow(
    nodes: list[str | int],
    edges: list[list[str | int]],
    capacities: dict[str | int, dict[str | int, float]],
    source: str | int,
    sink: str | int,
) -> dict[str, Any]:
    """Compute maximum flow using Edmonds-Karp algorithm."""
    return get_graph_theory_tool().maximum_flow(
        nodes, edges, capacities, source, sink,
    )


def connected_components(
    nodes: list[str | int],
    edges: list[list[str | int]],
    *,
    directed: bool = False,
) -> dict[str, Any]:
    """Find connected components of a graph."""
    return get_graph_theory_tool().connected_components(
        nodes, edges, directed=directed,
    )


def strongly_connected_components(
    nodes: list[str | int],
    edges: list[list[str | int]],
) -> dict[str, Any]:
    """Find strongly connected components using Tarjan's algorithm."""
    return get_graph_theory_tool().strongly_connected_components(
        nodes, edges,
    )


def topological_sort(
    nodes: list[str | int],
    edges: list[list[str | int]],
) -> dict[str, Any]:
    """Return a topological ordering of a DAG."""
    return get_graph_theory_tool().topological_sort(nodes, edges)


def is_bipartite(
    nodes: list[str | int],
    edges: list[list[str | int]],
) -> dict[str, Any]:
    """Check whether a graph is bipartite."""
    return get_graph_theory_tool().is_bipartite(nodes, edges)


def graph_coloring(
    nodes: list[str | int],
    edges: list[list[str | int]],
    *,
    max_colors: int = 10,
) -> dict[str, Any]:
    """Find a greedy graph coloring."""
    return get_graph_theory_tool().graph_coloring(
        nodes, edges, max_colors=max_colors,
    )


def centrality_degree(
    nodes: list[str | int],
    edges: list[list[str | int]],
    *,
    directed: bool = False,
) -> dict[str, Any]:
    """Compute degree centrality for every node."""
    return get_graph_theory_tool().centrality_degree(
        nodes, edges, directed=directed,
    )


def is_tree(
    nodes: list[str | int],
    edges: list[list[str | int]],
    *,
    directed: bool = False,
) -> dict[str, Any]:
    """Check whether the graph is a tree."""
    return get_graph_theory_tool().is_tree(
        nodes, edges, directed=directed,
    )


__all__ = [
    "GraphTheoryTool",
    "all_pairs_shortest_paths",
    "centrality_degree",
    "connected_components",
    "get_graph_theory_tool",
    "graph_coloring",
    "is_bipartite",
    "is_tree",
    "maximum_flow",
    "minimum_spanning_tree",
    "shortest_path",
    "strongly_connected_components",
    "topological_sort",
]