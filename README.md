# 🔍 WhatChanged

> **Causal attribution between system snapshots.**
> Not just *what* changed — *what caused what*.

[![CI](https://github.com/YOUR_USERNAME/whatchanged/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/whatchanged/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

When metrics change after a deploy, config change, or traffic spike, everyone asks: **"What caused this?"**

Current tools tell you _what_ changed. WhatChanged tells you **_what caused what_** — by building causal graphs from before/after metric snapshots and identifying structural breaks.

## What is WhatChanged?

WhatChanged is a Python tool that:

1. Takes **two sets of metrics** (before and after a system event)
2. **Discovers the causal structure** in each using constraint-based algorithms (PC, GES, FCI)
3. **Diffs the two causal graphs** to find structural breaks (new edges, removed edges, strength changes)
4. **Attributes metric changes** to the minimal set of causal breaks that explain them
5. **Generates natural language explanations** via LLM, grounded in the structural analysis

### Key Features

- 🏠 **Local-first** — Ollama is the default LLM runtime
- 🔬 **Causally grounded** — Uses actual causal discovery, not correlation
- 📊 **Data-driven** — Works with real metrics (CSV/JSON)
- 🎯 **Minimal attribution** — Surfaces the *smallest* set of breaks that explain changes
- 🚫 **No telemetry** — Everything runs locally

---

## Why WhatChanged? Can't an LLM Just Do This?

| | Ask an LLM | WhatChanged |
|---|---|---|
| **Input** | Prose description of an incident | Actual before/after metric data |
| **Method** | Pattern matching on training data | Constraint-based causal discovery |
| **Output** | A paragraph of plausible narrative | Structural breaks with p-values |
| **Root cause** | "It was probably X" | "X is upstream of all changes (p<0.01)" |
| **Reproducible** | No — different answer each time | Yes — deterministic given same data |
| **Queryable** | No — one-shot prose | Yes — traverse the causal graph |
| **Distinguishes correlation from causation** | Poorly | By design |

### The Core Difference

An LLM says: _"The error rate increased, possibly due to the deploy."_

WhatChanged says: _"A new causal edge `queue_depth → error_rate` (strength 0.82, p<0.01) appeared after the deploy. Before the deploy, queue depth had no effect on errors. This structural break explains 94% of the error rate increase. The traffic spike is downstream and not the root cause."_

---

## Quick Start

### 1. Install

```bash
pip install -e .
```

For causal discovery algorithms (optional but recommended):
```bash
pip install -e ".[discovery]"
```

### 2. Set up an LLM (optional — for explanations only)

```bash
# Ollama (default, local, free)
brew install ollama && ollama pull llama3.2

# Or set any provider in .env
cp .env.example .env
```

### 3. Try it now

```bash
# Generate test data and run analysis
python tests/fixtures/generate_synthetic.py --scenario deployment \
  --before test_before.csv --after test_after.csv

whatchanged compare --before test_before.csv --after test_after.csv
```

---

## Try It — Hands-On Examples

### 🚀 Example 1: Deployment Goes Wrong

**📄 The scenario:**

> v2.1.0 deployed at 10:00 AM. The new release changed request batching logic.
> Within 30 minutes: CPU jumped from 45% to 65%, latency doubled from 150ms to 280ms,
> queue depth tripled from 50 to 120, and error rate spiked from 2% to 9%.
>
> **Metrics before** (100 observations, 5 metrics): request_rate, cpu_usage, p95_latency, queue_depth, error_rate
> **Metrics after** (100 observations, same 5 metrics): same columns, different values and relationships

**❓ Question:** *"Did the deploy cause the error rate spike, or was it the traffic?"*

<details>
<summary><b>💬 What a plain LLM says</b></summary>

> *"The error rate spike was likely caused by the deploy. CPU usage increased significantly, which led to higher latency and queue buildup. The combination of these factors probably caused the errors. You should check the new batching logic for performance issues."*

Reasonable — but it says "probably" and "likely." It can't tell you **which causal relationship actually changed**. Was it CPU → latency that got worse? Or did a **new** relationship appear? The LLM doesn't know — it's guessing from the narrative.

</details>

**🕸️ What WhatChanged produces:**

```bash
python tests/fixtures/generate_synthetic.py --scenario deployment \
  --before deploy_before.csv --after deploy_after.csv

whatchanged compare -b deploy_before.csv -a deploy_after.csv
```

```
📊 Metric Changes
┏━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━┓
┃ Metric        ┃  Before ┃   After ┃        Δ ┃  Change ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━┩
│ error_rate    │  0.0200 │  0.0900 │  +0.0700 │  +350%  │
│ p95_latency   │ 150.000 │ 280.000 │ +130.000 │   +87%  │
│ queue_depth   │  50.000 │ 120.000 │  +70.000 │  +140%  │
│ cpu_usage     │  0.4500 │  0.6500 │  +0.2000 │   +44%  │
└───────────────┴─────────┴─────────┴──────────┴─────────┘

🔀 Causal Breaks
┏━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━┳━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━┓
┃ Type    ┃ Cause         ┃ → ┃ Effect        ┃ Before┃ After ┃
┡━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━╇━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━┩
│ + NEW   │ queue_depth   │ → │ error_rate    │  —    │ 0.85  │
│ ~ CHG   │ cpu_usage     │ → │ p95_latency   │ 0.35  │ 0.78  │
│ - GONE  │ request_rate  │ → │ queue_depth   │ 0.65  │  —    │
└─────────┴───────────────┴───┴───────────────┴───────┴───────┘

🎯 Root Causes
  → [NEW EDGE] queue_depth → error_rate (strength: 0.85, p=0.003)
```

> **WhatChanged's answer:**
>
> 1. **A new causal relationship appeared** — queue_depth now directly causes error_rate (0.85 strength). Before the deploy, this edge didn't exist.
> 2. **The cpu → latency link got stronger** — from 0.35 to 0.78 (+123%).
> 3. **The request_rate → queue_depth link disappeared** — queues now fill independently of traffic.
>
> **Root cause:** The deploy created a new `queue_depth → error_rate` pathway. Errors aren't from traffic — they're from queue backpressure caused by the new batching logic.
>
> **Action:** Check the batching queue's overflow/timeout handling.

---

### 🔥 Example 2: Traffic Spike vs Memory Leak

**📄 The scenario:**

> Weekend traffic doubled from 500 to 1000 req/s. Simultaneously, memory usage crept from 60% to 85%.
> Response time increased and errors appeared. The on-call engineer suspects the traffic spike,
> but the memory team suspects a leak.

**❓ Question:** *"Is it the traffic spike or the memory leak causing errors?"*

<details>
<summary><b>💬 What a plain LLM says</b></summary>

> *"The traffic spike likely caused the increased response times and errors. However, the memory increase could also be a contributing factor. It's probably a combination of both — the doubled traffic put more pressure on the system while memory usage was already elevated."*

The LLM hedges: "probably a combination." It can't structurally determine whether traffic → errors or memory → errors is the real causal path.

</details>

**🕸️ What WhatChanged produces:**

```bash
python examples/traffic_spike_analysis.py
```

> **WhatChanged's answer:**
>
> The graph shows traffic and memory have **separate downstream pathways**:
> - `memory_usage → gc_pause_ms → response_time → error_rate`
> - `request_rate → response_time` (weak, unchanged)
>
> **The structural break is in the memory pathway.** A new edge `memory_usage → gc_pause_ms` appeared (strength 0.79), and `gc_pause_ms → response_time` strengthened from 0.2 to 0.65.
>
> **Verdict:** The memory leak is the root cause. Traffic contributed to response_time but not through any **new** causal mechanism. The memory leak created a new causal chain that didn't exist before.

---

### ⚙️ Example 3: Config Change Impact

**📄 The scenario:**

> Thread pool reduced from 200 → 50 as a cost optimisation. Shortly after: latency spiked,
> throughput dropped, and request rejections appeared.

**❓ Question:** *"Did the thread pool change cause the latency spike?"*

<details>
<summary><b>💬 What a plain LLM says</b></summary>

> *"Reducing the thread pool from 200 to 50 likely caused the latency spike due to thread contention. With fewer threads available, requests queue up, increasing response times and eventually causing rejections."*

Correct direction, but it's inferring from general knowledge about thread pools, not from your specific system's data.

</details>

**🕸️ What WhatChanged produces:**

```bash
python examples/config_change_analysis.py
```

> **WhatChanged's answer:**
>
> The graph identifies `thread_count` as the **source node** with the highest downstream impact:
> - `thread_count → request_latency` (strength: 0.82, **new edge**)
> - `thread_count → connection_pool` (strength: 0.71, **new edge**)
> - `thread_count → throughput` (strength increased 0.3 → 0.85)
>
> Three new causal edges appeared from `thread_count` — before the change, thread count had minimal causal impact (the pool was large enough to be irrelevant). After the reduction, it became the **dominant cause** of latency, pool saturation, and throughput drops.
>
> **Action:** The thread pool is now a bottleneck. Either revert to 200 or find the optimal minimum through load testing.

---

### 📊 Example 4: Bring Your Own Data

```bash
# Prepare your before/after CSV files
# Format: columns = metric names, rows = observations

whatchanged compare \
  --before my_metrics_before.csv \
  --after my_metrics_after.csv \
  --output report.json \
  --context "Deployed v3.2.0 at 14:00 UTC"

# With graph visualisation
whatchanged compare -b before.csv -a after.csv --show-graphs

# With LLM explanation
whatchanged compare -b before.csv -a after.csv --explain

# Focus on specific metrics
whatchanged compare -b before.csv -a after.csv --focus error_rate,latency_p95
```

### 🐍 Example 5: Python API

```python
from whatchanged.data.loader import Snapshot
from whatchanged.attribution.engine import run_attribution

before = Snapshot(metrics={
    "request_rate": [1200, 1180, 1210, ...],  # 100 observations
    "cpu_usage": [0.45, 0.44, 0.46, ...],
    "error_rate": [0.02, 0.02, 0.02, ...],
})

after = Snapshot(metrics={
    "request_rate": [1200, 1190, 1220, ...],
    "cpu_usage": [0.65, 0.64, 0.66, ...],
    "error_rate": [0.09, 0.08, 0.10, ...],
})

report = run_attribution(before, after)

# What broke?
for brk in report.breaks:
    print(brk)
# → [NEW EDGE] queue_depth → error_rate (strength: 0.85, p=0.003)

# Root cause?
for rc in report.minimal_set:
    if rc.is_root_cause:
        print(f"Root: {rc.causal_break}, affects: {rc.affected_metrics}")

# Save for later
report.save("analysis.json")
```

---

## CLI Reference

| Command | Description |
|---------|-------------|
| `whatchanged compare -b FILE -a FILE` | Compare two snapshots |
| `whatchanged compare ... --explain` | Add LLM explanation |
| `whatchanged compare ... --show-graphs` | Open interactive diff graph |
| `whatchanged compare ... --algorithm ges` | Use GES instead of PC |
| `whatchanged compare ... --focus m1,m2` | Focus on specific metrics |
| `whatchanged explain --analysis FILE` | Explain a saved analysis |
| `whatchanged providers` | Show LLM provider status |

### Compare Options

| Flag | Default | Description |
|------|---------|-------------|
| `--algorithm` | `pc` | Discovery algorithm: `pc`, `ges`, `fci` |
| `--alpha` | `0.05` | Significance level for independence tests |
| `--threshold` | `0.1` | Minimum strength change to report |
| `--context` | — | Context text (deploy notes, etc.) |
| `--output` | — | Save report to JSON |

---

## Architecture

```
Snapshot A (before)     Snapshot B (after)
       │                       │
       ▼                       ▼
┌──────────────────┐    ┌──────────────────┐
│ Causal Discovery │    │ Causal Discovery │
│  (PC / GES / FCI)│    │  (PC / GES / FCI)│
└──────────────────┘    └──────────────────┘
       │                       │
       └───────────┬───────────┘
                   ▼
          ┌─────────────────┐
          │  Graph Diff      │  ← Edge additions, removals, strength changes
          └─────────────────┘
                   │
                   ▼
          ┌─────────────────┐
          │  Attribution     │  ← Trace metric changes to causal breaks
          │  Engine          │
          └─────────────────┘
                   │
                   ▼
          ┌─────────────────┐
          │  LLM Explainer   │  ← Natural language summary (optional)
          └─────────────────┘
                   │
                   ▼
               Output Report
```

---

## Project Structure

```
whatchanged/
├── whatchanged/
│   ├── config.py              # Pydantic settings
│   ├── cli.py                 # Typer CLI
│   ├── data/
│   │   ├── loader.py          # CSV/JSON → Snapshot
│   │   ├── preprocessor.py    # Normalisation, missing values
│   │   └── validator.py       # Data quality checks
│   ├── discovery/
│   │   ├── algorithms.py      # PC, GES, FCI wrappers
│   │   ├── independence.py    # Fisher's Z, partial correlation
│   │   └── constraints.py     # Background knowledge
│   ├── graph/
│   │   ├── builder.py         # CausalGraph → NetworkX
│   │   ├── diff.py            # Before/after comparison
│   │   └── visualizer.py      # Interactive diff rendering
│   ├── attribution/
│   │   ├── engine.py          # Core attribution orchestrator
│   │   ├── pathfinding.py     # Upstream/downstream traversal
│   │   └── ranking.py         # Impact ranking, minimal set
│   ├── llm/
│   │   ├── adapter.py         # LiteLLM wrapper
│   │   ├── prompts.py         # Explanation templates
│   │   └── formatter.py       # Report → LLM context
│   └── api/
│       ├── server.py          # FastAPI app
│       └── routes.py          # REST endpoints
├── tests/
│   ├── conftest.py
│   ├── test_discovery.py
│   ├── test_graph_diff.py
│   └── test_attribution.py
└── examples/
    ├── deployment_analysis.py
    ├── traffic_spike_analysis.py
    └── config_change_analysis.py
```

---

## Input Data Format

### CSV (wide format — recommended)

```csv
request_rate,cpu_usage,p95_latency,queue_depth,error_rate
1200.0,0.45,150.0,50.0,0.02
1205.0,0.46,152.0,51.0,0.02
...
```

Each row is one observation. Columns are metric names. Provide 20+ rows for stable results.

### JSON

```json
{
  "metrics": {
    "request_rate": [1200.0, 1205.0, ...],
    "cpu_usage": [0.45, 0.46, ...],
    "p95_latency": [150.0, 152.0, ...]
  },
  "metadata": {"version": "v1.2.3"},
  "context": "Normal traffic day"
}
```

---

## LLM Providers

| Provider | Setup | Model |
|----------|-------|-------|
| **Ollama** (default) | `brew install ollama && ollama pull llama3.2` | `llama3.2` |
| OpenAI | Set `OPENAI_API_KEY` | `gpt-4o` |
| Anthropic | Set `ANTHROPIC_API_KEY` | `claude-sonnet-4-5-20250929` |
| Groq | Set `GROQ_API_KEY` | `llama-3.1-70b-versatile` |

```bash
# Configure in .env
WHATCHANGED_LLM_PROVIDER=ollama
WHATCHANGED_LLM_MODEL=llama3.2
```

> **Note:** The LLM is only used for the `--explain` flag. All causal analysis (discovery, diffing, attribution) runs without any LLM.

---

## Development

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Test
pytest tests/ -v

# Lint
ruff check . && ruff format --check .

# Type check
mypy whatchanged/ --ignore-missing-imports
```

---

## Philosophy

WhatChanged is built on the principle that **correlation is not causation, especially in production systems**.

> *❌ "Errors and latency moved together"* — That's correlation.
> *✅ "A new causal edge from queue_depth to error_rate appeared after the deploy"* — That's causation.

The core value is the **structural analysis** — the LLM explanation is additive, not core.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, PR process, and code style guidelines.

## License

MIT — see [LICENSE](LICENSE).
