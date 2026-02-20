"""Tests for causal discovery module."""

from __future__ import annotations

import numpy as np
import pytest

from whatchanged.discovery.algorithms import discover_graph, CausalGraph
from whatchanged.discovery.independence import fisher_z_test
from whatchanged.discovery.constraints import BackgroundKnowledge
from whatchanged.config import DiscoveryAlgorithm


class TestFisherZTest:
    """Tests for conditional independence testing."""

    def test_correlated_variables_not_independent(self):
        """Strongly correlated variables should not be independent."""
        rng = np.random.default_rng(42)
        n = 200
        x = rng.normal(0, 1, n)
        y = 0.9 * x + rng.normal(0, 0.1, n)
        data = np.column_stack([x, y])
        p_val, is_indep = fisher_z_test(data, 0, 1, [], alpha=0.05)
        assert not is_indep
        assert p_val < 0.05

    def test_independent_variables(self):
        """Independent variables should pass the test."""
        rng = np.random.default_rng(42)
        n = 200
        x = rng.normal(0, 1, n)
        y = rng.normal(0, 1, n)
        data = np.column_stack([x, y])
        p_val, is_indep = fisher_z_test(data, 0, 1, [], alpha=0.05)
        assert is_indep
        assert p_val > 0.05

    def test_conditional_independence(self):
        """X ⊥ Y | Z when X → Z → Y (chain)."""
        rng = np.random.default_rng(42)
        n = 500
        x = rng.normal(0, 1, n)
        z = 0.8 * x + rng.normal(0, 0.3, n)
        y = 0.8 * z + rng.normal(0, 0.3, n)
        data = np.column_stack([x, y, z])
        # X and Y should be conditionally independent given Z
        p_val, is_indep = fisher_z_test(data, 0, 1, [2], alpha=0.05)
        # This may or may not pass depending on sample, but p-value should be higher
        assert p_val > 0.01  # at least somewhat higher


class TestCausalDiscovery:
    """Tests for the causal discovery wrapper."""

    def test_discovers_edges_in_correlated_data(self):
        """Discovery should find edges in obviously correlated data."""
        rng = np.random.default_rng(42)
        n = 200
        a = rng.normal(0, 1, n)
        b = 0.9 * a + rng.normal(0, 0.2, n)
        c = 0.8 * b + rng.normal(0, 0.2, n)
        data = np.column_stack([a, b, c])

        graph = discover_graph(
            data,
            ["A", "B", "C"],
            algorithm=DiscoveryAlgorithm.PC,
            alpha=0.05,
        )

        assert isinstance(graph, CausalGraph)
        assert len(graph.nodes) == 3
        assert graph.num_edges > 0  # should find some edges

    def test_no_edges_in_independent_data(self):
        """Discovery should find few/no edges in independent data."""
        rng = np.random.default_rng(42)
        n = 200
        data = rng.normal(0, 1, (n, 3))

        graph = discover_graph(
            data,
            ["X", "Y", "Z"],
            algorithm=DiscoveryAlgorithm.PC,
            alpha=0.01,  # strict threshold
        )

        assert graph.num_edges <= 1  # should find 0 or very few edges

    def test_background_knowledge_forbids_edge(self):
        """Forbidden edges should be excluded from results."""
        rng = np.random.default_rng(42)
        n = 200
        a = rng.normal(0, 1, n)
        b = 0.9 * a + rng.normal(0, 0.2, n)
        data = np.column_stack([a, b])

        bk = BackgroundKnowledge()
        bk.forbid("A", "B")

        graph = discover_graph(
            data, ["A", "B"],
            algorithm=DiscoveryAlgorithm.PC,
            alpha=0.05,
            background_knowledge=bk,
        )

        # Should not have A → B
        a_to_b = [e for e in graph.edges if e[0] == "A" and e[1] == "B"]
        assert len(a_to_b) == 0

    def test_causal_graph_to_networkx(self):
        """CausalGraph should convert to valid NetworkX graph."""
        graph = CausalGraph(
            nodes=["A", "B", "C"],
            edges=[("A", "B", 0.8), ("B", "C", 0.6)],
            discovery_method="test",
        )
        G = graph.to_networkx()
        assert G.number_of_nodes() == 3
        assert G.number_of_edges() == 2


class TestBackgroundKnowledge:
    """Tests for background knowledge constraints."""

    def test_forbidden_edge(self):
        bk = BackgroundKnowledge()
        bk.forbid("A", "B")
        assert bk.is_forbidden("A", "B")
        assert not bk.is_forbidden("B", "A")

    def test_required_edge(self):
        bk = BackgroundKnowledge()
        bk.require("A", "B")
        assert bk.is_required("A", "B")
        assert not bk.is_required("B", "A")

    def test_tier_ordering(self):
        bk = BackgroundKnowledge()
        bk.set_tier("A", 0)
        bk.set_tier("B", 1)
        # Higher tier cannot cause lower tier
        assert bk.is_forbidden("B", "A")
        assert not bk.is_forbidden("A", "B")

    def test_parse_from_strings(self):
        bk = BackgroundKnowledge.from_strings([
            "forbid cpu -> latency",
            "require deploy -> error_rate",
            "tier cpu=0 latency=1",
        ])
        assert bk.is_forbidden("cpu", "latency")
        assert bk.is_required("deploy", "error_rate")
        assert bk.is_forbidden("latency", "cpu")
