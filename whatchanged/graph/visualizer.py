"""Graph visualisation — side-by-side before/after with diff highlighting."""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx

from whatchanged.discovery.algorithms import CausalGraph
from whatchanged.graph.diff import CausalBreak

logger = logging.getLogger(__name__)


def render_diff_graph(
    graph_before: CausalGraph,
    graph_after: CausalGraph,
    breaks: list[CausalBreak],
    output_path: str | Path = "whatchanged_diff.html",
) -> Path:
    """
    Render an interactive diff graph showing before/after changes.

    Colours:
      - Green edges: newly added
      - Red edges: removed (shown dashed)
      - Yellow edges: strength changed
      - Blue edges: unchanged
    """
    try:
        from pyvis.network import Network
    except ImportError:
        logger.warning("pyvis not installed — skipping visualisation")
        return Path(output_path)

    output_path = Path(output_path)
    net = Network(
        height="700px",
        width="100%",
        directed=True,
        bgcolor="#1a1a2e",
        font_color="white",
    )
    net.set_options("""
    {
        "physics": {
            "barnesHut": {"gravitationalConstant": -3000, "springLength": 150},
            "stabilization": {"iterations": 100}
        },
        "edges": {"arrows": {"to": {"enabled": true, "scaleFactor": 0.8}}},
        "nodes": {"font": {"size": 14}},
        "interaction": {"hover": true}
    }
    """)

    # Collect all nodes
    all_nodes = set(graph_before.nodes) | set(graph_after.nodes)
    before_only = set(graph_before.nodes) - set(graph_after.nodes)
    after_only = set(graph_after.nodes) - set(graph_before.nodes)

    # Index breaks
    added_edges = {(b.cause, b.effect) for b in breaks if b.break_type == "edge_added"}
    removed_edges = {(b.cause, b.effect) for b in breaks if b.break_type == "edge_removed"}
    changed_edges = {(b.cause, b.effect) for b in breaks if b.break_type == "strength_changed"}
    reversed_edges = {(b.cause, b.effect) for b in breaks if b.break_type == "edge_reversed"}

    # Add nodes
    for node in all_nodes:
        color = "#e94560" if node in before_only else "#0f3460" if node in after_only else "#16213e"
        border = "#e94560" if node in before_only else "#00d2ff" if node in after_only else "#533483"
        net.add_node(
            node,
            label=node,
            color={"background": color, "border": border},
            shape="box",
            borderWidth=2,
        )

    # Add after-graph edges with diff highlighting
    after_edge_set = {(c, e) for c, e, _ in graph_after.edges}
    for cause, effect, strength in graph_after.edges:
        if (cause, effect) in added_edges:
            color = "#00ff88"  # green = new
            title = f"NEW: {cause} → {effect} (strength: {strength:.2f})"
            width = 3
        elif (cause, effect) in changed_edges:
            color = "#ffd700"  # yellow = changed
            b = next(b for b in breaks if b.cause == cause and b.effect == effect and b.break_type == "strength_changed")
            title = f"CHANGED: {b.before_strength:.2f} → {b.after_strength:.2f}"
            width = 3
        elif (cause, effect) in reversed_edges:
            color = "#ff6600"  # orange = reversed
            title = f"REVERSED: was {effect} → {cause}"
            width = 3
        else:
            color = "#4a90d9"  # blue = unchanged
            title = f"{cause} → {effect} (strength: {strength:.2f})"
            width = 1.5
        net.add_edge(cause, effect, color=color, title=title, width=width)

    # Add removed edges (dashed red)
    for cause, effect, strength in graph_before.edges:
        if (cause, effect) in removed_edges:
            net.add_edge(
                cause,
                effect,
                color="#e94560",
                title=f"REMOVED: {cause} → {effect} (was: {strength:.2f})",
                width=2,
                dashes=True,
            )

    net.save_graph(str(output_path))
    logger.info("Diff graph saved to %s", output_path)
    return output_path


def render_single_graph(
    causal_graph: CausalGraph,
    output_path: str | Path = "causal_graph.html",
    title: str = "Causal Graph",
) -> Path:
    """Render a single causal graph as an interactive HTML page."""
    try:
        from pyvis.network import Network
    except ImportError:
        logger.warning("pyvis not installed — skipping visualisation")
        return Path(output_path)

    output_path = Path(output_path)
    net = Network(
        height="600px",
        width="100%",
        directed=True,
        bgcolor="#1a1a2e",
        font_color="white",
        heading=title,
    )

    for node in causal_graph.nodes:
        net.add_node(
            node,
            label=node,
            color={"background": "#16213e", "border": "#533483"},
            shape="box",
            borderWidth=2,
        )

    for cause, effect, strength in causal_graph.edges:
        width = max(1, strength * 4)
        net.add_edge(
            cause,
            effect,
            color="#4a90d9",
            title=f"{cause} → {effect} ({strength:.2f})",
            width=width,
        )

    net.save_graph(str(output_path))
    logger.info("Graph saved to %s", output_path)
    return output_path
