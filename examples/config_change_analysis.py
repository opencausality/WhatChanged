"""Example: Config change analysis — did the config change cause the performance drop?"""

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
        "[bold]WhatChanged — Config Change Analysis[/bold]\n"
        "Thread pool reduced from 200 → 50 — did it cause the latency spike?",
        border_style="magenta",
    ))

    rng = np.random.default_rng(77)
    n = 80

    # Before — 200 threads, system healthy
    before = Snapshot(
        metrics={
            "thread_count": (rng.normal(200, 10, n)).tolist(),
            "request_latency": (rng.normal(50, 5, n)).tolist(),
            "connection_pool": (rng.normal(80, 5, n)).tolist(),
            "throughput": (rng.normal(5000, 200, n)).tolist(),
            "rejection_rate": (np.clip(rng.normal(0.001, 0.0005, n), 0, 1)).tolist(),
        },
        context="Thread pool size = 200, normal config",
    )

    # After — 50 threads, contention issues
    threads_after = rng.normal(50, 5, n)
    after = Snapshot(
        metrics={
            "thread_count": threads_after.tolist(),
            "request_latency": (200 - 2 * threads_after + rng.normal(0, 10, n)).tolist(),
            "connection_pool": (0.5 * threads_after + rng.normal(10, 3, n)).tolist(),
            "throughput": (30 * threads_after + rng.normal(0, 100, n)).tolist(),
            "rejection_rate": (np.clip(0.01 * (200 - threads_after) / 200 + rng.normal(0.01, 0.005, n), 0, 1)).tolist(),
        },
        context="Thread pool reduced to 50 as cost optimisation",
    )

    console.print("\n🔬 Running causal attribution...\n")
    report = run_attribution(before, after, min_samples=5)

    for mc in report.metric_changes:
        console.print(f"  📊 {mc}")

    console.print(f"\n[bold]{len(report.breaks)}[/bold] causal breaks\n")
    for brk in report.breaks:
        console.print(f"  {brk}")

    console.print("\n── Verdict ──")
    root_causes = [rb for rb in report.minimal_set if rb.is_root_cause]
    if root_causes:
        for rc in root_causes:
            console.print(f"  🎯 Root cause: {rc.causal_break}")
            console.print(f"     Downstream impact: {', '.join(rc.affected_metrics)}")
    else:
        console.print("  No clear root cause identified in the structural changes.")

    console.print()


if __name__ == "__main__":
    main()
