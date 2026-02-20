"""Graph diffing — compare two causal graphs and identify structural breaks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from whatchanged.discovery.algorithms import CausalGraph

logger = logging.getLogger(__name__)


@dataclass
class CausalBreak:
    """A structural difference between two causal graphs."""

    break_type: str  # "edge_added", "edge_removed", "strength_changed", "edge_reversed"
    cause: str
    effect: str
    before_strength: float | None
    after_strength: float | None
    significance: float  # p-value or confidence measure
    details: str = ""

    @property
    def strength_delta(self) -> float | None:
        if self.before_strength is not None and self.after_strength is not None:
            return self.after_strength - self.before_strength
        return None

    def __str__(self) -> str:
        if self.break_type == "edge_added":
            return (
                f"[NEW EDGE] {self.cause} → {self.effect} "
                f"(strength: {self.after_strength:.2f}, p={self.significance:.3f})"
            )
        elif self.break_type == "edge_removed":
            return (
                f"[REMOVED]  {self.cause} → {self.effect} "
                f"(was: {self.before_strength:.2f})"
            )
        elif self.break_type == "strength_changed":
            return (
                f"[CHANGED]  {self.cause} → {self.effect} "
                f"({self.before_strength:.2f} → {self.after_strength:.2f}, "
                f"Δ={self.strength_delta:+.2f})"
            )
        elif self.break_type == "edge_reversed":
            return (
                f"[REVERSED] {self.cause} ↔ {self.effect} "
                f"(direction flipped)"
            )
        return f"[{self.break_type}] {self.cause} → {self.effect}"


def compute_causal_breaks(
    graph_before: CausalGraph,
    graph_after: CausalGraph,
    *,
    strength_threshold: float = 0.1,
) -> list[CausalBreak]:
    """
    Compare two causal graphs and identify structural breaks.

    Break types:
      - edge_added: edge exists in after but not before
      - edge_removed: edge exists in before but not after
      - strength_changed: edge in both but strength differs > threshold
      - edge_reversed: A→B became B→A

    Args:
        graph_before: Causal graph from before the change
        graph_after: Causal graph from after the change
        strength_threshold: Minimum strength delta to report

    Returns:
        List of CausalBreak objects, sorted by significance
    """
    # Index edges by (cause, effect)
    before_edges: dict[tuple[str, str], float] = {
        (c, e): s for c, e, s in graph_before.edges
    }
    after_edges: dict[tuple[str, str], float] = {
        (c, e): s for c, e, s in graph_after.edges
    }

    breaks: list[CausalBreak] = []

    # Detect new edges
    for (cause, effect), strength in after_edges.items():
        if (cause, effect) not in before_edges:
            # Check if reversed edge existed → edge_reversed
            if (effect, cause) in before_edges:
                breaks.append(CausalBreak(
                    break_type="edge_reversed",
                    cause=cause,
                    effect=effect,
                    before_strength=before_edges[(effect, cause)],
                    after_strength=strength,
                    significance=0.01,  # Reversals are highly significant
                    details=f"Direction changed: {effect}→{cause} became {cause}→{effect}",
                ))
            else:
                breaks.append(CausalBreak(
                    break_type="edge_added",
                    cause=cause,
                    effect=effect,
                    before_strength=None,
                    after_strength=strength,
                    significance=_estimate_significance(strength),
                    details=f"New causal relationship: {cause} → {effect}",
                ))

    # Detect removed edges
    for (cause, effect), strength in before_edges.items():
        if (cause, effect) not in after_edges and (effect, cause) not in after_edges:
            breaks.append(CausalBreak(
                break_type="edge_removed",
                cause=cause,
                effect=effect,
                before_strength=strength,
                after_strength=None,
                significance=_estimate_significance(strength),
                details=f"Causal relationship disappeared: {cause} → {effect}",
            ))

    # Detect strength changes
    for (cause, effect), before_strength in before_edges.items():
        if (cause, effect) in after_edges:
            after_strength = after_edges[(cause, effect)]
            delta = abs(after_strength - before_strength)
            if delta >= strength_threshold:
                breaks.append(CausalBreak(
                    break_type="strength_changed",
                    cause=cause,
                    effect=effect,
                    before_strength=before_strength,
                    after_strength=after_strength,
                    significance=_estimate_significance(delta),
                    details=(
                        f"Edge strength {'increased' if after_strength > before_strength else 'decreased'} "
                        f"by {delta:.2f}"
                    ),
                ))

    # Sort by significance (most significant first)
    breaks.sort(key=lambda b: b.significance)

    logger.info(
        "Found %d causal breaks: %d added, %d removed, %d changed, %d reversed",
        len(breaks),
        sum(1 for b in breaks if b.break_type == "edge_added"),
        sum(1 for b in breaks if b.break_type == "edge_removed"),
        sum(1 for b in breaks if b.break_type == "strength_changed"),
        sum(1 for b in breaks if b.break_type == "edge_reversed"),
    )

    return breaks


def summarise_breaks(breaks: list[CausalBreak]) -> dict[str, Any]:
    """Generate a summary dict of all breaks for reports."""
    return {
        "total_breaks": len(breaks),
        "added": [
            {"cause": b.cause, "effect": b.effect, "strength": b.after_strength}
            for b in breaks if b.break_type == "edge_added"
        ],
        "removed": [
            {"cause": b.cause, "effect": b.effect, "was_strength": b.before_strength}
            for b in breaks if b.break_type == "edge_removed"
        ],
        "changed": [
            {
                "cause": b.cause,
                "effect": b.effect,
                "before": b.before_strength,
                "after": b.after_strength,
                "delta": b.strength_delta,
            }
            for b in breaks if b.break_type == "strength_changed"
        ],
        "reversed": [
            {"cause": b.cause, "effect": b.effect}
            for b in breaks if b.break_type == "edge_reversed"
        ],
    }


def _estimate_significance(strength_or_delta: float) -> float:
    """
    Rough significance estimate based on effect size.

    Lower = more significant (like a p-value).
    In production, this would use bootstrap resampling.
    """
    # Simple heuristic: strong effects are more significant
    return max(0.001, 1.0 - strength_or_delta)
