"""Ranking — rank causal breaks by impact on changed metrics."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from whatchanged.discovery.algorithms import CausalGraph
from whatchanged.graph.diff import CausalBreak
from whatchanged.attribution.pathfinding import find_downstream_metrics, compute_path_strength

logger = logging.getLogger(__name__)


@dataclass
class RankedBreak:
    """A causal break ranked by its downstream impact."""

    causal_break: CausalBreak
    affected_metrics: list[str]
    total_impact: float  # sum of path strengths to affected metrics
    is_root_cause: bool  # no upstream breaks

    @property
    def impact_score(self) -> float:
        """Combined score considering break significance and downstream impact."""
        return self.total_impact * (1.0 - self.causal_break.significance)


def rank_breaks(
    breaks: list[CausalBreak],
    graph_after: CausalGraph,
    changed_metrics: list[str],
) -> list[RankedBreak]:
    """
    Rank causal breaks by their impact on changed metrics.

    Breaks that explain more metric changes with higher confidence
    are ranked higher.
    """
    ranked: list[RankedBreak] = []

    # Identify which breaks are potential root causes (no other break upstream)
    break_nodes = set()
    for b in breaks:
        break_nodes.add(b.cause)
        break_nodes.add(b.effect)

    for brk in breaks:
        # Find downstream changed metrics
        downstream = find_downstream_metrics(
            brk.cause if brk.break_type != "edge_removed" else brk.effect,
            graph_after,
            changed_metrics,
        )

        # Compute total impact
        total = 0.0
        for metric in downstream:
            from whatchanged.attribution.pathfinding import trace_causal_path
            paths = trace_causal_path(brk.cause, metric, graph_after)
            if paths:
                strongest = max(compute_path_strength(p, graph_after) for p in paths)
                total += strongest
            else:
                total += 0.1  # direct involvement

        # Check if this is a root cause (no upstream breaks point to it)
        is_root = not any(
            other.effect == brk.cause
            for other in breaks
            if other is not brk
        )

        ranked.append(RankedBreak(
            causal_break=brk,
            affected_metrics=downstream,
            total_impact=round(total, 4),
            is_root_cause=is_root,
        ))

    # Sort by impact score (highest first)
    ranked.sort(key=lambda r: r.impact_score, reverse=True)
    return ranked


def find_minimal_attribution_set(
    ranked_breaks: list[RankedBreak],
    changed_metrics: list[str],
) -> list[RankedBreak]:
    """
    Return the smallest set of breaks that explains all changed metrics.

    Greedy set cover: pick the break that explains the most unexplained
    metrics, repeat until all are explained.
    """
    unexplained = set(changed_metrics)
    selected: list[RankedBreak] = []

    for rb in ranked_breaks:
        if not unexplained:
            break
        covered = set(rb.affected_metrics) & unexplained
        if covered:
            selected.append(rb)
            unexplained -= covered

    if unexplained:
        logger.warning(
            "Could not attribute %d metric(s) to any break: %s (likely exogenous changes)",
            len(unexplained),
            sorted(unexplained),
        )

    return selected
