"""Test fixtures for WhatChanged."""

from __future__ import annotations

import numpy as np
import pytest

from whatchanged.config import WhatChangedSettings, DiscoveryAlgorithm
from whatchanged.data.loader import Snapshot
from whatchanged.discovery.algorithms import CausalGraph
from whatchanged.graph.diff import CausalBreak


@pytest.fixture
def settings():
    """Test settings."""
    return WhatChangedSettings(
        llm_provider="ollama",
        llm_model="test-model",
        discovery_algorithm="pc",
        alpha=0.05,
        min_samples=5,
    )


@pytest.fixture
def simple_snapshot_before():
    """Before snapshot with correlated metrics."""
    rng = np.random.default_rng(42)
    n = 50
    a = rng.normal(10, 2, n)
    b = 0.8 * a + rng.normal(0, 1, n)
    c = 0.6 * b + rng.normal(0, 0.5, n)
    return Snapshot(
        metrics={
            "cpu_usage": a.tolist(),
            "queue_depth": b.tolist(),
            "latency": c.tolist(),
        },
        context="Normal operation",
    )


@pytest.fixture
def simple_snapshot_after():
    """After snapshot with changed structure."""
    rng = np.random.default_rng(42)
    n = 50
    a = rng.normal(10, 2, n)
    b = 0.3 * a + rng.normal(0, 1, n)  # weaker relationship
    c = 0.6 * b + rng.normal(0, 0.5, n)
    return Snapshot(
        metrics={
            "cpu_usage": a.tolist(),
            "queue_depth": b.tolist(),
            "latency": c.tolist(),
        },
        context="After deploy v2.1.0",
    )


@pytest.fixture
def graph_before():
    """Pre-built before graph."""
    return CausalGraph(
        nodes=["cpu_usage", "queue_depth", "latency", "error_rate"],
        edges=[
            ("cpu_usage", "queue_depth", 0.78),
            ("queue_depth", "latency", 0.65),
            ("latency", "error_rate", 0.45),
        ],
        discovery_method="pc",
    )


@pytest.fixture
def graph_after():
    """Pre-built after graph with changes."""
    return CausalGraph(
        nodes=["cpu_usage", "queue_depth", "latency", "error_rate"],
        edges=[
            ("cpu_usage", "queue_depth", 0.35),  # strength changed
            ("queue_depth", "latency", 0.65),     # unchanged
            ("queue_depth", "error_rate", 0.82),  # new edge
        ],
        discovery_method="pc",
    )


@pytest.fixture
def sample_breaks():
    """Pre-built breaks for testing."""
    return [
        CausalBreak(
            break_type="strength_changed",
            cause="cpu_usage",
            effect="queue_depth",
            before_strength=0.78,
            after_strength=0.35,
            significance=0.01,
        ),
        CausalBreak(
            break_type="edge_added",
            cause="queue_depth",
            effect="error_rate",
            before_strength=None,
            after_strength=0.82,
            significance=0.005,
        ),
        CausalBreak(
            break_type="edge_removed",
            cause="latency",
            effect="error_rate",
            before_strength=0.45,
            after_strength=None,
            significance=0.02,
        ),
    ]
