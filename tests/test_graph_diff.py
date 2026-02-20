"""Tests for graph diff module."""

from __future__ import annotations

import pytest

from whatchanged.discovery.algorithms import CausalGraph
from whatchanged.graph.diff import compute_causal_breaks, summarise_breaks, CausalBreak
from whatchanged.graph.builder import build_networkx_graph, save_graph, load_graph


class TestGraphDiff:
    """Tests for causal break detection."""

    def test_detect_added_edge(self, graph_before, graph_after):
        breaks = compute_causal_breaks(graph_before, graph_after)
        added = [b for b in breaks if b.break_type == "edge_added"]
        assert any(b.cause == "queue_depth" and b.effect == "error_rate" for b in added)

    def test_detect_removed_edge(self, graph_before, graph_after):
        breaks = compute_causal_breaks(graph_before, graph_after)
        removed = [b for b in breaks if b.break_type == "edge_removed"]
        assert any(b.cause == "latency" and b.effect == "error_rate" for b in removed)

    def test_detect_strength_change(self, graph_before, graph_after):
        breaks = compute_causal_breaks(graph_before, graph_after)
        changed = [b for b in breaks if b.break_type == "strength_changed"]
        assert any(b.cause == "cpu_usage" and b.effect == "queue_depth" for b in changed)

    def test_detect_reversed_edge(self):
        before = CausalGraph(
            nodes=["A", "B"],
            edges=[("A", "B", 0.7)],
            discovery_method="test",
        )
        after = CausalGraph(
            nodes=["A", "B"],
            edges=[("B", "A", 0.6)],
            discovery_method="test",
        )
        breaks = compute_causal_breaks(before, after)
        reversed_breaks = [b for b in breaks if b.break_type == "edge_reversed"]
        assert len(reversed_breaks) == 1
        assert reversed_breaks[0].cause == "B"
        assert reversed_breaks[0].effect == "A"

    def test_no_breaks_identical_graphs(self):
        graph = CausalGraph(
            nodes=["A", "B", "C"],
            edges=[("A", "B", 0.8), ("B", "C", 0.6)],
            discovery_method="test",
        )
        breaks = compute_causal_breaks(graph, graph)
        assert len(breaks) == 0

    def test_strength_threshold(self, graph_before, graph_after):
        # High threshold should filter out small changes
        breaks_strict = compute_causal_breaks(graph_before, graph_after, strength_threshold=0.5)
        breaks_relaxed = compute_causal_breaks(graph_before, graph_after, strength_threshold=0.01)
        assert len(breaks_strict) <= len(breaks_relaxed)

    def test_break_str_representation(self, sample_breaks):
        for brk in sample_breaks:
            s = str(brk)
            assert brk.cause in s
            assert brk.effect in s

    def test_summarise_breaks(self, sample_breaks):
        summary = summarise_breaks(sample_breaks)
        assert summary["total_breaks"] == 3
        assert len(summary["added"]) == 1
        assert len(summary["removed"]) == 1
        assert len(summary["changed"]) == 1


class TestGraphBuilder:
    """Tests for graph construction and serialisation."""

    def test_build_networkx(self, graph_before):
        G = build_networkx_graph(graph_before)
        assert G.number_of_nodes() == 4
        assert G.number_of_edges() == 3

    def test_save_and_load(self, graph_before, tmp_path):
        path = tmp_path / "test_graph.json"
        save_graph(graph_before, path)
        loaded = load_graph(path)
        assert loaded.nodes == graph_before.nodes
        assert len(loaded.edges) == len(graph_before.edges)

    def test_edge_weights_preserved(self, graph_before):
        G = build_networkx_graph(graph_before)
        edge_data = G.get_edge_data("cpu_usage", "queue_depth")
        assert edge_data is not None
        assert abs(edge_data["weight"] - 0.78) < 0.01
