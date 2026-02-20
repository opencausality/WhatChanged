"""Formatter — structure causal analysis data for LLM consumption."""

from __future__ import annotations

from whatchanged.attribution.engine import AttributionReport


def format_for_llm(report: AttributionReport, context: str | None = None) -> dict[str, str]:
    """
    Format an AttributionReport into prompt-ready strings.

    Returns a dict of template variables ready for prompt substitution.
    """
    # Format breaks
    breaks_str = ""
    for i, brk in enumerate(report.breaks, 1):
        breaks_str += f"  {i}. {brk}\n"
    if not breaks_str:
        breaks_str = "  No structural breaks detected.\n"

    # Format metric changes
    changes_str = ""
    for mc in report.metric_changes:
        changes_str += f"  - {mc}\n"
    if not changes_str:
        changes_str = "  No significant metric changes observed.\n"

    # Format attributions
    attr_str = ""
    for attr in report.attributions:
        if attr.causal_breaks:
            break_names = ", ".join(str(b) for b in attr.causal_breaks[:3])
            attr_str += f"  - {attr.metric}: caused by {break_names}\n"
            for path in attr.upstream_paths[:2]:
                attr_str += f"    Path: {' → '.join(path)}\n"
        else:
            attr_str += f"  - {attr.metric}: no upstream breaks (likely exogenous)\n"
    if not attr_str:
        attr_str = "  No attributions computed.\n"

    # Context
    ctx = context or "No additional context provided."

    # Root causes
    root_causes = [
        rb.causal_break.cause
        for rb in report.minimal_set
        if rb.is_root_cause
    ]
    if root_causes:
        ctx += f"\n  Root cause candidates: {', '.join(root_causes)}"

    return {
        "breaks": breaks_str,
        "metric_changes": changes_str,
        "attributions": attr_str,
        "context": ctx,
    }
