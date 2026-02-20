"""Pathfinding — traverse causal graphs to trace breaks to metric changes."""

from __future__ import annotations

import logging

import networkx as nx

from whatchanged.discovery.algorithms import CausalGraph
from whatchanged.graph.diff import CausalBreak

logger = logging.getLogger(__name__)


def find_upstream_breaks(
    metric: str,
    graph_after: CausalGraph,
    breaks: list[CausalBreak],
) -> list[CausalBreak]:
    """
    Find all causal breaks that are upstream of a given metric.

    A break is upstream if there exists a directed path from the break's
    cause or effect to the metric in the after graph.
    """
    G = graph_after.to_networkx()
    upstream: list[CausalBreak] = []

    for brk in breaks:
        # Check if either end of the break is upstream of the metric
        nodes_to_check = [brk.cause, brk.effect]
        for node in nodes_to_check:
            if node == metric:
                upstream.append(brk)
                break
            if node in G and metric in G:
                try:
                    if nx.has_path(G, node, metric):
                        upstream.append(brk)
                        break
                except nx.NetworkXError:
                    continue

    return upstream


def find_downstream_metrics(
    break_node: str,
    graph: CausalGraph,
    changed_metrics: list[str],
) -> list[str]:
    """
    Find all changed metrics that are downstream of a break point.

    Returns only those metrics from changed_metrics that have a
    directed path from break_node.
    """
    G = graph.to_networkx()
    if break_node not in G:
        return []

    downstream = []
    for metric in changed_metrics:
        if metric == break_node:
            downstream.append(metric)
        elif metric in G:
            try:
                if nx.has_path(G, break_node, metric):
                    downstream.append(metric)
            except nx.NetworkXError:
                continue

    return downstream


def trace_causal_path(
    source: str,
    target: str,
    graph: CausalGraph,
) -> list[list[str]] | None:
    """
    Find all directed paths from source to target in the causal graph.

    Returns list of paths, each path being a list of node names.
    """
    G = graph.to_networkx()
    if source not in G or target not in G:
        return None

    try:
        paths = list(nx.all_simple_paths(G, source, target, cutoff=10))
        return [list(p) for p in paths] if paths else None
    except nx.NetworkXError:
        return None


def compute_path_strength(path: list[str], graph: CausalGraph) -> float:
    """Compute the cumulative strength of a path (product of edge strengths)."""
    G = graph.to_networkx()
    strength = 1.0
    for i in range(len(path) - 1):
        edge_data = G.get_edge_data(path[i], path[i + 1])
        if edge_data:
            strength *= edge_data.get("weight", 0.5)
        else:
            return 0.0
    return round(strength, 4)
