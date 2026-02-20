"""Prompt templates for LLM-based explanation generation."""

SYSTEM_PROMPT = """You are a causal analysis expert specialising in system observability and root cause analysis.

You receive structured causal analysis data — causal graphs, structural breaks, and metric changes — and produce clear, actionable engineering explanations.

Rules:
1. Only explain what the data supports — never speculate beyond the evidence.
2. Use precise cause-and-effect language: "X caused Y" or "X contributed to Y."
3. Distinguish between root causes (upstream) and downstream effects.
4. Recommend specific investigation steps when possible.
5. Keep explanations under 200 words.
6. Use engineering-appropriate language (latency, throughput, error rate, etc.)."""

EXPLANATION_PROMPT = """Analyse the following causal attribution results and explain what happened in clear engineering language.

## Causal Breaks Detected
{breaks}

## Metric Changes Observed
{metric_changes}

## Attribution (which breaks caused which metric changes)
{attributions}

## Context
{context}

Provide a clear explanation of:
1. What changed structurally in the system's causal relationships.
2. Which metric changes are caused by each structural break.
3. What is the root cause (the upstream break that explains the most changes).
4. Recommended next steps for investigation or remediation.

Keep your explanation under 200 words and focus on actionable insights."""

COMPARISON_PROMPT = """Compare these two causal graphs and explain the key differences:

## Before Graph
Nodes: {before_nodes}
Edges: {before_edges}

## After Graph
Nodes: {after_nodes}
Edges: {after_edges}

## Structural Breaks
{breaks}

Explain the most important structural changes in plain engineering language."""
