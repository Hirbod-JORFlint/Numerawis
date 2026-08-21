"""Tests for graph theory tools.

Covers: shortest_path, all_pairs_shortest_paths, minimum_spanning_tree,
maximum_flow, connected_components, strongly_connected_components,
topological_sort, is_bipartite, graph_coloring, centrality_degree, is_tree.
"""

from __future__ import annotations

import pytest


class TestShortestPath:
    """Tests for the shortest_path tool."""

    def test_simple_path(self) -> None:
        from numerawis.tools.graph_theory import shortest_path

        result = shortest_path(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"]],
            source="A", target="C",
        )
        r = result["result"]
        assert r["path"] == ["A", "B", "C"]
        assert r["length"] == 2

    def test_no_path(self) -> None:
        from numerawis.tools.graph_theory import shortest_path

        result = shortest_path(
            nodes=["A", "B", "C"],
            edges=[["A", "B"]],
            source="A", target="C",
        )
        r = result["result"]
        assert r["exists"] is False

    def test_weighted_path(self) -> None:
        from numerawis.tools.graph_theory import shortest_path

        result = shortest_path(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"], ["A", "C"]],
            source="A", target="C",
            weighted=True,
            weights={"A": {"B": 1, "C": 10}, "B": {"C": 2}},
        )
        r = result["result"]
        assert r["path"] == ["A", "B", "C"]
        assert r["length"] == 3


class TestAllPairsShortestPaths:
    """Tests for the all_pairs_shortest_paths tool."""

    def test_triangle_graph(self) -> None:
        from numerawis.tools.graph_theory import all_pairs_shortest_paths

        result = all_pairs_shortest_paths(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"], ["A", "C"]],
        )
        assert result["status"] == "success"
        assert "distances" in result["result"]


class TestMinimumSpanningTree:
    """Tests for the minimum_spanning_tree tool."""

    def test_simple_mst(self) -> None:
        from numerawis.tools.graph_theory import minimum_spanning_tree

        result = minimum_spanning_tree(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"], ["A", "C"]],
            edge_weights={"A": {"B": 1, "C": 4}, "B": {"C": 2}},
        )
        assert result["status"] == "success"
        assert "mst_edges" in result["result"]


class TestMaximumFlow:
    """Tests for the maximum_flow tool."""

    def test_simple_flow(self) -> None:
        from numerawis.tools.graph_theory import maximum_flow

        result = maximum_flow(
            nodes=["S", "A", "B", "T"],
            edges=[["S", "A"], ["S", "B"], ["A", "T"], ["B", "T"]],
            capacities={"S": {"A": 10, "B": 5}, "A": {"T": 10}, "B": {"T": 5}},
            source="S", sink="T",
        )
        assert result["status"] == "success"
        assert result["result"]["max_flow"] == 15


class TestConnectedComponents:
    """Tests for the connected_components tool."""

    def test_disconnected_graph(self) -> None:
        from numerawis.tools.graph_theory import connected_components

        result = connected_components(
            nodes=["A", "B", "C", "D"],
            edges=[["A", "B"], ["C", "D"]],
        )
        assert result["status"] == "success"
        assert result["result"]["count"] == 2


class TestStronglyConnectedComponents:
    """Tests for the strongly_connected_components tool."""

    def test_directed_cycle(self) -> None:
        from numerawis.tools.graph_theory import strongly_connected_components

        result = strongly_connected_components(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"], ["C", "A"]],
        )
        assert result["status"] == "success"
        assert result["result"]["count"] == 1


class TestTopologicalSort:
    """Tests for the topological_sort tool."""

    def test_simple_dag(self) -> None:
        from numerawis.tools.graph_theory import topological_sort

        result = topological_sort(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"]],
        )
        assert result["status"] == "success"
        order = result["result"]["ordering"]
        assert order.index("A") < order.index("B")
        assert order.index("B") < order.index("C")


class TestIsBipartite:
    """Tests for the is_bipartite tool."""

    def test_bipartite_graph(self) -> None:
        from numerawis.tools.graph_theory import is_bipartite

        result = is_bipartite(
            nodes=["A", "B", "C", "D"],
            edges=[["A", "C"], ["A", "D"], ["B", "C"], ["B", "D"]],
        )
        assert result["status"] == "success"
        r = result["result"]
        bipartite = r.get("bipartite", r.get("is_bipartite", False))
        assert bipartite is True

    def test_odd_cycle_not_bipartite(self) -> None:
        from numerawis.tools.graph_theory import is_bipartite

        result = is_bipartite(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"], ["A", "C"]],
        )
        assert result["status"] == "success"
        r = result["result"]
        bipartite = r.get("bipartite", r.get("is_bipartite", True))
        assert bipartite is False


class TestGraphColoring:
    """Tests for the graph_coloring tool."""

    def test_simple_coloring(self) -> None:
        from numerawis.tools.graph_theory import graph_coloring

        result = graph_coloring(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"]],
        )
        assert result["status"] == "success"
        assert "coloring" in result["result"]


class TestCentralityDegree:
    """Tests for the centrality_degree tool."""

    def test_star_graph(self) -> None:
        from numerawis.tools.graph_theory import centrality_degree

        result = centrality_degree(
            nodes=["A", "B", "C", "D"],
            edges=[["A", "B"], ["A", "C"], ["A", "D"]],
        )
        assert result["status"] == "success"
        r = result["result"]
        # Check centrality values exist
        assert "centrality" in r or "most_central" in r


class TestIsTree:
    """Tests for the is_tree tool."""

    def test_simple_tree(self) -> None:
        from numerawis.tools.graph_theory import is_tree

        result = is_tree(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["A", "C"]],
        )
        assert result["status"] == "success"
        assert result["result"]["is_tree"] is True

    def test_cycle_not_tree(self) -> None:
        from numerawis.tools.graph_theory import is_tree

        result = is_tree(
            nodes=["A", "B", "C"],
            edges=[["A", "B"], ["B", "C"], ["A", "C"]],
        )
        assert result["status"] == "success"
        assert result["result"]["is_tree"] is False