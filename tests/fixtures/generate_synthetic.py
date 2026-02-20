"""Generate synthetic test datasets with known causal structures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def generate_linear_break(
    n_samples: int = 100,
    seed: int = 42,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """
    Generate before/after data for a linear chain A → B → C.

    Break: strength of A → B changes from 0.8 to 0.3 after.
    """
    rng = np.random.default_rng(seed)

    # Before: strong A → B → C
    a_before = rng.normal(10, 2, n_samples)
    b_before = 0.8 * a_before + rng.normal(0, 1, n_samples)
    c_before = 0.6 * b_before + rng.normal(0, 0.5, n_samples)

    # After: weak A → B → C
    a_after = rng.normal(10, 2, n_samples)
    b_after = 0.3 * a_after + rng.normal(0, 1, n_samples)
    c_after = 0.6 * b_after + rng.normal(0, 0.5, n_samples)

    before = {
        "request_rate": a_before.tolist(),
        "queue_depth": b_before.tolist(),
        "latency_p95": c_before.tolist(),
    }
    after = {
        "request_rate": a_after.tolist(),
        "queue_depth": b_after.tolist(),
        "latency_p95": c_after.tolist(),
    }
    return before, after


def generate_new_edge(
    n_samples: int = 100,
    seed: int = 42,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """
    Generate data where a new edge B → error_rate appears.

    Before: A → B, C independent
    After:  A → B → C (new edge B → C)
    """
    rng = np.random.default_rng(seed)

    # Before: A → B, C is independent noise
    a_before = rng.normal(5, 1, n_samples)
    b_before = 0.7 * a_before + rng.normal(0, 0.5, n_samples)
    c_before = rng.normal(0.02, 0.005, n_samples)

    # After: A → B → C (new causal link)
    a_after = rng.normal(5, 1, n_samples)
    b_after = 0.7 * a_after + rng.normal(0, 0.5, n_samples)
    c_after = 0.1 * b_after + rng.normal(0.02, 0.005, n_samples)

    before = {
        "cpu_usage": a_before.tolist(),
        "queue_depth": b_before.tolist(),
        "error_rate": c_before.tolist(),
    }
    after = {
        "cpu_usage": a_after.tolist(),
        "queue_depth": b_after.tolist(),
        "error_rate": c_after.tolist(),
    }
    return before, after


def generate_deployment_scenario(
    n_samples: int = 100,
    seed: int = 42,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """
    Realistic deployment scenario.

    Before: request_rate → cpu → latency → error_rate (weak)
    After: request_rate → cpu → latency → error_rate (strong, new edge queue → errors)
    """
    rng = np.random.default_rng(seed)

    # Before — healthy system
    req = rng.normal(1200, 100, n_samples)
    cpu = 0.3 * req / 1200 + rng.normal(0.45, 0.05, n_samples)
    lat = 50 * cpu + rng.normal(150, 10, n_samples)
    queue = 0.03 * req + rng.normal(50, 5, n_samples)
    err = rng.normal(0.02, 0.005, n_samples)

    before = {
        "request_rate": req.tolist(),
        "cpu_usage": cpu.tolist(),
        "p95_latency": lat.tolist(),
        "queue_depth": queue.tolist(),
        "error_rate": np.clip(err, 0, 1).tolist(),
    }

    # After — post-deploy problem
    req2 = rng.normal(1200, 100, n_samples)
    cpu2 = 0.5 * req2 / 1200 + rng.normal(0.65, 0.05, n_samples)  # higher CPU
    lat2 = 80 * cpu2 + rng.normal(280, 20, n_samples)  # higher latency
    queue2 = 0.06 * req2 + rng.normal(120, 15, n_samples)  # deeper queues
    err2 = 0.05 * queue2 / 100 + rng.normal(0.09, 0.02, n_samples)  # errors from queue

    after = {
        "request_rate": req2.tolist(),
        "cpu_usage": cpu2.tolist(),
        "p95_latency": lat2.tolist(),
        "queue_depth": queue2.tolist(),
        "error_rate": np.clip(err2, 0, 1).tolist(),
    }

    return before, after


def save_as_csv(data: dict[str, list[float]], path: str | Path) -> None:
    """Save metric data as wide-format CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(data.keys())
    n = len(next(iter(data.values())))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(n):
            writer.writerow([round(data[k][i], 4) for k in keys])


def save_as_json(data: dict[str, list[float]], path: str | Path) -> None:
    """Save metric data as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rounded = {k: [round(v, 4) for v in vals] for k, vals in data.items()}
    with open(path, "w") as f:
        json.dump({"metrics": rounded}, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic test data")
    parser.add_argument("--scenario", choices=["linear_break", "new_edge", "deployment"],
                       default="deployment")
    parser.add_argument("--before", default="test_before.csv")
    parser.add_argument("--after", default="test_after.csv")
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()

    generators = {
        "linear_break": generate_linear_break,
        "new_edge": generate_new_edge,
        "deployment": generate_deployment_scenario,
    }

    before, after = generators[args.scenario](n_samples=args.samples)
    save_as_csv(before, args.before)
    save_as_csv(after, args.after)
    print(f"Generated {args.scenario}: {args.before}, {args.after}")
