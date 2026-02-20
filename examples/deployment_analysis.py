"""Example: Deployment analysis — compare metrics before/after a deploy."""

from __future__ import annotations

import sys
from pathlib import Path

# Add parent to path for running without install
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from whatchanged.data.loader import Snapshot
from whatchanged.attribution.engine import run_attribution
from whatchanged.graph.diff import summarise_breaks

console = Console()


def main() -> None:
    console.print(Panel(
        "[bold]WhatChanged — Deployment Analysis[/bold]\n"
        "Comparing production metrics before and after deploying v2.1.0",
        border_style="cyan",
    ))

    # Generate realistic before/after data
    rng = np.random.default_rng(42)
    n = 100

    # Before — healthy system
    before = Snapshot(
        metrics={
            "request_rate": (rng.normal(1200, 100, n)).tolist(),
            "cpu_usage": (0.3 + rng.normal(0, 0.05, n)).tolist(),
            "p95_latency": (rng.normal(150, 10, n)).tolist(),
            "queue_depth": (rng.normal(50, 5, n)).tolist(),
            "error_rate": (np.clip(rng.normal(0.02, 0.005, n), 0, 1)).tolist(),
        },
        context="Normal operation, v2.0.9",
    )

    # After — post-deploy issue
    cpu_after = 0.5 + rng.normal(0, 0.05, n)
    queue_after = rng.normal(120, 15, n)
    after = Snapshot(
        metrics={
            "request_rate": (rng.normal(1200, 100, n)).tolist(),
            "cpu_usage": cpu_after.tolist(),
            "p95_latency": (80 * cpu_after + rng.normal(200, 20, n)).tolist(),
            "queue_depth": queue_after.tolist(),
            "error_rate": (np.clip(0.05 * queue_after / 100 + rng.normal(0.05, 0.02, n), 0, 1)).tolist(),
        },
        context="After deploying v2.1.0 with new batching logic",
    )

    # Run attribution
    console.print("\n🔬 Running causal attribution...\n")
    report = run_attribution(before, after, min_samples=5)

    # Display results
    console.print(f"Found [bold]{len(report.breaks)}[/bold] causal breaks")
    console.print(f"Found [bold]{len(report.metric_changes)}[/bold] changed metrics")

    for mc in report.metric_changes:
        sign = "+" if mc.pct_change > 0 else ""
        console.print(f"  {mc.name}: {mc.before_mean:.2f} → {mc.after_mean:.2f} ({sign}{mc.pct_change:.0f}%)")

    console.print("\n── Causal Breaks ──")
    for brk in report.breaks:
        console.print(f"  {brk}")

    console.print("\n── Root Causes ──")
    for rb in report.minimal_set:
        if rb.is_root_cause:
            console.print(f"  🎯 {rb.causal_break}")
            console.print(f"     Affects: {', '.join(rb.affected_metrics)}")

    if report.exogenous_changes:
        console.print(f"\n⚠️  Unexplained: {', '.join(report.exogenous_changes)}")

    console.print()


if __name__ == "__main__":
    main()
