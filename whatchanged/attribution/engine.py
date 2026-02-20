"""Attribution engine — core orchestrator for causal attribution analysis."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from whatchanged.data.loader import Snapshot
from whatchanged.data.preprocessor import preprocess_snapshot, align_snapshots
from whatchanged.data.validator import validate_pair
from whatchanged.discovery.algorithms import CausalGraph, discover_graph
from whatchanged.discovery.constraints import BackgroundKnowledge
from whatchanged.graph.diff import CausalBreak, compute_causal_breaks, summarise_breaks
from whatchanged.attribution.pathfinding import find_upstream_breaks, trace_causal_path
from whatchanged.attribution.ranking import (
    RankedBreak,
    rank_breaks,
    find_minimal_attribution_set,
)
from whatchanged.config import DiscoveryAlgorithm

logger = logging.getLogger(__name__)


@dataclass
class MetricChange:
    """An observed metric change between snapshots."""

    name: str
    before_mean: float
    after_mean: float
    delta: float
    pct_change: float
    is_significant: bool

    def __str__(self) -> str:
        sign = "+" if self.delta > 0 else ""
        return f"{self.name}: {self.before_mean:.2f} → {self.after_mean:.2f} ({sign}{self.pct_change:.0f}%)"


@dataclass
class Attribution:
    """Attribution of a metric change to causal breaks."""

    metric: str
    change: MetricChange
    causal_breaks: list[CausalBreak]
    upstream_paths: list[list[str]]
    explanation: str = ""

    def __str__(self) -> str:
        paths_str = " | ".join(" → ".join(p) for p in self.upstream_paths[:3])
        return f"{self.change} ← Breaks: {len(self.causal_breaks)}, Paths: {paths_str or 'direct'}"


@dataclass
class AttributionReport:
    """Complete attribution analysis report."""

    graph_before: CausalGraph
    graph_after: CausalGraph
    breaks: list[CausalBreak]
    metric_changes: list[MetricChange]
    attributions: list[Attribution]
    ranked_breaks: list[RankedBreak]
    minimal_set: list[RankedBreak]
    exogenous_changes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to JSON-friendly dict."""
        return {
            "summary": {
                "total_breaks": len(self.breaks),
                "metrics_changed": len(self.metric_changes),
                "attributable": len(self.attributions),
                "exogenous": len(self.exogenous_changes),
                "root_causes": [
                    rb.causal_break.cause
                    for rb in self.minimal_set
                    if rb.is_root_cause
                ],
            },
            "breaks": summarise_breaks(self.breaks),
            "metric_changes": [
                {
                    "metric": mc.name,
                    "before": mc.before_mean,
                    "after": mc.after_mean,
                    "delta": mc.delta,
                    "pct_change": mc.pct_change,
                }
                for mc in self.metric_changes
            ],
            "attributions": [
                {
                    "metric": a.metric,
                    "change": str(a.change),
                    "breaks": [str(b) for b in a.causal_breaks],
                    "paths": a.upstream_paths,
                }
                for a in self.attributions
            ],
            "ranking": [
                {
                    "break": str(rb.causal_break),
                    "affected_metrics": rb.affected_metrics,
                    "impact": rb.total_impact,
                    "is_root_cause": rb.is_root_cause,
                }
                for rb in self.ranked_breaks
            ],
        }

    def save(self, path: str | Path) -> None:
        """Save report to JSON."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("Report saved to %s", path)


def run_attribution(
    before: Snapshot,
    after: Snapshot,
    *,
    algorithm: DiscoveryAlgorithm = DiscoveryAlgorithm.PC,
    alpha: float = 0.05,
    strength_threshold: float = 0.1,
    significance_threshold: float = 0.1,
    background_knowledge: BackgroundKnowledge | None = None,
    min_samples: int = 20,
) -> AttributionReport:
    """
    Run the full causal attribution pipeline.

    1. Validate → 2. Preprocess → 3. Discover graphs → 4. Diff → 5. Attribute
    """
    # Step 1: Validate
    validation = validate_pair(before, after, min_samples=min_samples)
    if not validation.is_valid:
        raise ValueError(f"Validation failed: {'; '.join(validation.errors)}")

    # Step 2: Align and preprocess
    before, after = align_snapshots(before, after)
    before_proc = preprocess_snapshot(before)
    after_proc = preprocess_snapshot(after)

    columns = before_proc.metric_names
    before_data = before_proc.to_dataframe().values
    after_data = after_proc.to_dataframe().values

    # Step 3: Discover causal graphs
    logger.info("Discovering causal structure in 'before' snapshot...")
    graph_before = discover_graph(
        before_data, columns,
        algorithm=algorithm, alpha=alpha,
        background_knowledge=background_knowledge,
    )

    logger.info("Discovering causal structure in 'after' snapshot...")
    graph_after = discover_graph(
        after_data, columns,
        algorithm=algorithm, alpha=alpha,
        background_knowledge=background_knowledge,
    )

    # Step 4: Compute breaks
    breaks = compute_causal_breaks(graph_before, graph_after, strength_threshold=strength_threshold)

    # Step 5: Identify changed metrics
    metric_changes = _compute_metric_changes(before, after, significance_threshold)

    # Step 6: Attribute changes
    changed_metric_names = [mc.name for mc in metric_changes]
    attributions: list[Attribution] = []
    for mc in metric_changes:
        upstream = find_upstream_breaks(mc.name, graph_after, breaks)
        paths: list[list[str]] = []
        for brk in upstream:
            found = trace_causal_path(brk.cause, mc.name, graph_after)
            if found:
                paths.extend(found)

        attributions.append(Attribution(
            metric=mc.name,
            change=mc,
            causal_breaks=upstream,
            upstream_paths=paths,
        ))

    # Step 7: Rank and find minimal set
    ranked = rank_breaks(breaks, graph_after, changed_metric_names)
    minimal = find_minimal_attribution_set(ranked, changed_metric_names)

    # Identify exogenous changes
    attributed_metrics = set()
    for a in attributions:
        if a.causal_breaks:
            attributed_metrics.add(a.metric)
    exogenous = [mc.name for mc in metric_changes if mc.name not in attributed_metrics]

    report = AttributionReport(
        graph_before=graph_before,
        graph_after=graph_after,
        breaks=breaks,
        metric_changes=metric_changes,
        attributions=attributions,
        ranked_breaks=ranked,
        minimal_set=minimal,
        exogenous_changes=exogenous,
    )

    logger.info(
        "Attribution complete: %d breaks, %d metric changes, %d attributed, %d exogenous",
        len(breaks),
        len(metric_changes),
        len(attributions),
        len(exogenous),
    )

    return report


def _compute_metric_changes(
    before: Snapshot,
    after: Snapshot,
    threshold: float = 0.1,
) -> list[MetricChange]:
    """Identify metrics that changed significantly between snapshots."""
    changes: list[MetricChange] = []
    common = set(before.metric_names) & set(after.metric_names)

    for name in sorted(common):
        before_vals = np.array(before.metrics[name])
        after_vals = np.array(after.metrics[name])

        before_mean = float(np.mean(before_vals))
        after_mean = float(np.mean(after_vals))
        delta = after_mean - before_mean

        # Percentage change (handle zero baseline)
        if abs(before_mean) > 1e-10:
            pct = (delta / abs(before_mean)) * 100
        else:
            pct = 100.0 if abs(delta) > 1e-10 else 0.0

        # Significance: relative change > threshold
        is_sig = abs(pct) > threshold * 100

        if is_sig:
            changes.append(MetricChange(
                name=name,
                before_mean=round(before_mean, 4),
                after_mean=round(after_mean, 4),
                delta=round(delta, 4),
                pct_change=round(pct, 1),
                is_significant=True,
            ))

    changes.sort(key=lambda m: abs(m.pct_change), reverse=True)
    return changes
