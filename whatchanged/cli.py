"""CLI interface — Typer commands with Rich output."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from whatchanged import __version__
from whatchanged.config import configure_logging, DiscoveryAlgorithm

app = typer.Typer(
    name="whatchanged",
    help="🔍 WhatChanged — Causal attribution between system snapshots.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def version_callback(value: bool) -> None:
    if value:
        console.print(f"whatchanged {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", "-V", callback=version_callback, is_eager=True),
) -> None:
    """WhatChanged — discover what CAUSED metric changes, not just what changed."""


@app.command()
def compare(
    before: str = typer.Option(..., "--before", "-b", help="Path to before-snapshot CSV/JSON"),
    after: str = typer.Option(..., "--after", "-a", help="Path to after-snapshot CSV/JSON"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Save report to JSON"),
    context: Optional[str] = typer.Option(None, "--context", "-c", help="Context text (e.g. deploy notes)"),
    algorithm: str = typer.Option("pc", "--algorithm", help="Discovery algorithm: pc, ges, fci"),
    alpha: float = typer.Option(0.05, "--alpha", help="Significance level for independence tests"),
    threshold: float = typer.Option(0.1, "--threshold", help="Minimum strength change to report"),
    show_graphs: bool = typer.Option(False, "--show-graphs", help="Open interactive diff graph"),
    explain: bool = typer.Option(False, "--explain", "-e", help="Generate LLM explanation"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    focus: Optional[str] = typer.Option(None, "--focus", help="Comma-separated metric names to focus on"),
) -> None:
    """Compare two snapshots and identify causal breaks."""
    configure_logging("DEBUG" if verbose else "INFO")

    # Load snapshots
    from whatchanged.data.loader import load_snapshot

    console.print(f"\n📂 Loading [bold]before[/bold]: {before}")
    snap_before = load_snapshot(before, context=context)
    console.print(f"   {snap_before.num_observations} observations × {len(snap_before.metric_names)} metrics")

    console.print(f"📂 Loading [bold]after[/bold]:  {after}")
    snap_after = load_snapshot(after, context=context)
    console.print(f"   {snap_after.num_observations} observations × {len(snap_after.metric_names)} metrics")

    # Run attribution
    from whatchanged.attribution.engine import run_attribution

    algo = DiscoveryAlgorithm(algorithm.lower())
    console.print(f"\n🔬 Running causal discovery ({algo.value.upper()}, α={alpha})...")

    report = run_attribution(
        snap_before,
        snap_after,
        algorithm=algo,
        alpha=alpha,
        strength_threshold=threshold,
        min_samples=5,  # relaxed for demo usability
    )

    # Display results
    _display_metric_changes(report.metric_changes)
    _display_breaks(report.breaks)
    _display_attributions(report.attributions)
    _display_ranking(report.ranked_breaks)

    if report.exogenous_changes:
        console.print(f"\n⚠️  Exogenous changes (no upstream breaks): {', '.join(report.exogenous_changes)}")

    # Root cause summary
    root_causes = [rb for rb in report.minimal_set if rb.is_root_cause]
    if root_causes:
        console.print(Panel(
            "\n".join(f"  → {rb.causal_break}" for rb in root_causes),
            title="🎯 Root Causes",
            border_style="green",
        ))

    # Save report
    if output:
        report.save(output)
        console.print(f"\n✓ Report saved to [bold]{output}[/bold]")

    # Show graphs
    if show_graphs:
        from whatchanged.graph.visualizer import render_diff_graph
        graph_path = render_diff_graph(report.graph_before, report.graph_after, report.breaks)
        console.print(f"✓ Diff graph saved to [bold]{graph_path}[/bold]")
        import webbrowser
        webbrowser.open(str(graph_path))

    # LLM explanation
    if explain:
        _generate_explanation(report, context)

    console.print()


@app.command()
def explain_cmd(
    analysis: str = typer.Option(..., "--analysis", help="Path to saved analysis JSON"),
    context: Optional[str] = typer.Option(None, "--context", help="Additional context"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Generate an LLM explanation from a saved analysis."""
    configure_logging("DEBUG" if verbose else "INFO")

    console.print(f"📂 Loading analysis from {analysis}...")
    with open(analysis) as f:
        data = json.load(f)

    # Display summary
    summary = data.get("summary", {})
    console.print(Panel(
        f"Breaks: {summary.get('total_breaks', 0)} | "
        f"Metrics changed: {summary.get('metrics_changed', 0)} | "
        f"Root causes: {', '.join(summary.get('root_causes', []))}",
        title="Analysis Summary",
    ))

    # TODO: reconstruct report and generate LLM explanation
    console.print("\n💡 Use `whatchanged compare --explain` for live LLM explanations.")


@app.command()
def providers() -> None:
    """Show available LLM providers and current config."""
    from whatchanged.config import get_settings, LLMProvider

    settings = get_settings()

    table = Table(title="LLM Providers")
    table.add_column("Provider", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Model")

    for provider in LLMProvider:
        is_current = provider == settings.llm_provider
        status = "✓ active" if is_current else ""
        model = settings.resolved_model if is_current else ""
        table.add_row(provider.value, status, model)

    console.print(table)


def _display_metric_changes(changes: list) -> None:
    """Render metric changes as a Rich table."""
    if not changes:
        console.print("\n✓ No significant metric changes detected.")
        return

    table = Table(title="\n📊 Metric Changes")
    table.add_column("Metric", style="cyan")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right")
    table.add_column("Δ", justify="right")
    table.add_column("Change", justify="right")

    for mc in changes:
        delta_style = "red" if mc.delta > 0 and mc.name in ("error_rate",) else "green" if mc.delta < 0 else "yellow"
        sign = "+" if mc.pct_change > 0 else ""
        table.add_row(
            mc.name,
            f"{mc.before_mean:.4f}",
            f"{mc.after_mean:.4f}",
            f"{mc.delta:+.4f}",
            f"[{delta_style}]{sign}{mc.pct_change:.1f}%[/{delta_style}]",
        )

    console.print(table)


def _display_breaks(breaks: list) -> None:
    """Render causal breaks as a Rich table."""
    if not breaks:
        console.print("\n✓ No structural breaks detected — causal structure is stable.")
        return

    table = Table(title="\n🔀 Causal Breaks")
    table.add_column("Type", style="bold")
    table.add_column("Cause", style="cyan")
    table.add_column("→")
    table.add_column("Effect", style="cyan")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right")

    type_styles = {
        "edge_added": "[green]+ NEW[/green]",
        "edge_removed": "[red]- GONE[/red]",
        "strength_changed": "[yellow]~ CHG[/yellow]",
        "edge_reversed": "[magenta]⟲ REV[/magenta]",
    }

    for brk in breaks:
        before = f"{brk.before_strength:.2f}" if brk.before_strength is not None else "—"
        after = f"{brk.after_strength:.2f}" if brk.after_strength is not None else "—"
        table.add_row(
            type_styles.get(brk.break_type, brk.break_type),
            brk.cause, "→", brk.effect,
            before, after,
        )

    console.print(table)


def _display_attributions(attributions: list) -> None:
    """Render attributions."""
    attributed = [a for a in attributions if a.causal_breaks]
    if not attributed:
        return

    console.print("\n📌 [bold]Attributions[/bold]")
    for attr in attributed:
        paths = [" → ".join(p) for p in attr.upstream_paths[:2]]
        path_str = " | ".join(paths) if paths else "direct"
        console.print(f"  {attr.change}")
        console.print(f"    ← via: {path_str}", style="dim")


def _display_ranking(ranked: list) -> None:
    """Render break ranking."""
    if not ranked:
        return

    table = Table(title="\n🏆 Break Impact Ranking")
    table.add_column("#", justify="right")
    table.add_column("Break")
    table.add_column("Affected", justify="right")
    table.add_column("Impact", justify="right")
    table.add_column("Root?", justify="center")

    for i, rb in enumerate(ranked, 1):
        table.add_row(
            str(i),
            str(rb.causal_break),
            str(len(rb.affected_metrics)),
            f"{rb.total_impact:.2f}",
            "✓" if rb.is_root_cause else "",
        )

    console.print(table)


def _generate_explanation(report, context: str | None) -> None:
    """Generate LLM explanation of the analysis."""
    from whatchanged.llm.adapter import LLMAdapter
    from whatchanged.llm.prompts import SYSTEM_PROMPT, EXPLANATION_PROMPT
    from whatchanged.llm.formatter import format_for_llm

    console.print("\n🧠 Generating LLM explanation...")
    adapter = LLMAdapter()
    template_vars = format_for_llm(report, context)
    prompt = EXPLANATION_PROMPT.format(**template_vars)

    try:
        explanation = adapter.complete(prompt, system=SYSTEM_PROMPT)
        console.print(Panel(explanation, title="💡 Explanation", border_style="cyan"))
    except Exception as exc:
        console.print(f"[red]LLM explanation failed: {exc}[/red]")
        console.print("[dim]Run analysis without --explain, or check LLM configuration.[/dim]")


if __name__ == "__main__":
    app()
