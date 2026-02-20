"""Graph builder — wrap discovery output into a queryable causal graph."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import networkx as nx

from whatchanged.discovery.algorithms import CausalGraph

logger = logging.getLogger(__name__)


def build_networkx_graph(causal_graph: CausalGraph) -> nx.DiGraph:
    """Convert a CausalGraph into a NetworkX DiGraph with edge attributes."""
    G = nx.DiGraph()
    G.add_nodes_from(causal_graph.nodes)
    for cause, effect, strength in causal_graph.edges:
        G.add_edge(
            cause,
            effect,
            weight=strength,
            strength=strength,
            confidence=causal_graph.confidence.get((cause, effect), strength),
        )
    logger.info("Built graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
    return G


def save_graph(causal_graph: CausalGraph, path: str | Path) -> None:
    """Save a CausalGraph to JSON."""
    data = {
        "nodes": causal_graph.nodes,
        "edges": [
            {"cause": c, "effect": e, "strength": s}
            for c, e, s in causal_graph.edges
        ],
        "method": causal_graph.discovery_method,
        "metadata": causal_graph.metadata,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info("Graph saved to %s", path)


def load_graph(path: str | Path) -> CausalGraph:
    """Load a CausalGraph from JSON."""
    with open(path) as f:
        data = json.load(f)
    edges = [(e["cause"], e["effect"], e["strength"]) for e in data["edges"]]
    return CausalGraph(
        nodes=data["nodes"],
        edges=edges,
        discovery_method=data.get("method", "unknown"),
        metadata=data.get("metadata", {}),
    )
