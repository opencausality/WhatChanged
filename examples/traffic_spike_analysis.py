"""Example: Traffic spike analysis — was it the traffic or something else?"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from rich.console import Console
from rich.panel import Panel

from whatchanged.data.loader import Snapshot
from whatchanged.attribution.engine import run_attribution

console = Console()


def main() -> None:
    console.print(Panel(
        "[bold]WhatChanged — Traffic Spike Analysis[/bold]\n"
        "Did the traffic spike cause the errors, or was it something else?",
        border_style="yellow",
    ))

    rng = np.random.default_rng(99)
    n = 80

    # Before — normal traffic, no errors
    before = Snapshot(
        metrics={
            "request_rate": (rng.normal(500, 50, n)).tolist(),
            "response_time": (rng.normal(100, 10, n)).tolist(),
            "memory_usage": (rng.normal(60, 5, n)).tolist(),
            "error_rate": (np.clip(rng.normal(0.01, 0.003, n), 0, 1)).tolist(),
            "gc_pause_ms": (rng.normal(5, 1, n)).tolist(),
        },
        context="Normal weekend traffic",
    )

    # After — traffic doubled AND memory leak
    mem_after = rng.normal(85, 3, n)  # memory pressure
    after = Snapshot(
        metrics={
            "request_rate": (rng.normal(1000, 100, n)).tolist(),  # doubled
            "response_time": (20 * mem_after / 60 + rng.normal(50, 20, n)).tolist(),
            "memory_usage": mem_after.tolist(),  # high memory
            "error_rate": (np.clip(0.01 * mem_after / 60 + rng.normal(0.04, 0.01, n), 0, 1)).tolist(),
            "gc_pause_ms": (0.5 * mem_after + rng.normal(0, 3, n)).tolist(),  # GC from memory
        },
        context="Traffic surge + suspected memory leak",
    )

    console.print("\n🔬 Running causal attribution...\n")
    report = run_attribution(before, after, min_samples=5)

    console.print(f"[bold]{len(report.breaks)}[/bold] structural breaks detected\n")

    for mc in report.metric_changes:
        console.print(f"  📊 {mc}")

    console.print("\n── Causal Breaks ──")
    for brk in report.breaks:
        console.print(f"  {brk}")

    console.print("\n── Attribution Summary ──")
    for rb in report.ranked_breaks[:3]:
        metrics = ", ".join(rb.affected_metrics) if rb.affected_metrics else "none"
        root = " 🎯 ROOT CAUSE" if rb.is_root_cause else ""
        console.print(f"  {rb.causal_break}{root}")
        console.print(f"     → Affects: {metrics}", style="dim")

    console.print()


if __name__ == "__main__":
    main()
