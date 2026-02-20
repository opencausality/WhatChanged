"""Data validation — quality checks before causal discovery."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from whatchanged.data.loader import Snapshot

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of data quality validation."""

    is_valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.is_valid = False

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)


def validate_snapshot(
    snapshot: Snapshot,
    *,
    min_samples: int = 20,
    min_metrics: int = 2,
) -> ValidationResult:
    """
    Validate a snapshot for causal discovery readiness.

    Checks:
      - Minimum number of observations
      - Minimum number of metrics
      - No fully-null columns
      - All observation lists same length
      - Numeric values are finite
    """
    result = ValidationResult()

    # Check metrics exist
    if not snapshot.metrics:
        result.add_error("Snapshot has no metrics")
        return result

    # Check metric count
    n_metrics = len(snapshot.metrics)
    if n_metrics < min_metrics:
        result.add_error(
            f"Need at least {min_metrics} metrics for causal discovery, got {n_metrics}"
        )

    # Check observation counts
    lengths = {k: len(v) for k, v in snapshot.metrics.items()}
    unique_lengths = set(lengths.values())

    if len(unique_lengths) > 1:
        result.add_error(
            f"Metric observation counts are inconsistent: {lengths}. "
            "All metrics must have the same number of observations."
        )

    n_obs = snapshot.num_observations
    if n_obs < min_samples:
        result.add_error(
            f"Need at least {min_samples} observations for stable discovery, got {n_obs}"
        )

    if n_obs < 30:
        result.add_warning(
            f"Only {n_obs} observations — causal discovery results may be unstable. "
            "30+ observations recommended."
        )

    # Check for fully-null or non-numeric values
    for name, values in snapshot.metrics.items():
        if not values:
            result.add_error(f"Metric '{name}' has no observations")
            continue
        non_finite = sum(1 for v in values if not _is_finite(v))
        if non_finite == len(values):
            result.add_error(f"Metric '{name}' has no finite values")
        elif non_finite > 0:
            result.add_warning(
                f"Metric '{name}' has {non_finite}/{len(values)} non-finite values"
            )

    # Summarise
    if result.is_valid:
        logger.info("Validation passed: %d metrics, %d observations", n_metrics, n_obs)
    else:
        logger.error("Validation failed: %s", "; ".join(result.errors))

    for w in result.warnings:
        logger.warning("Validation warning: %s", w)

    return result


def validate_pair(
    before: Snapshot,
    after: Snapshot,
    *,
    min_samples: int = 20,
) -> ValidationResult:
    """Validate a before/after snapshot pair."""
    result = ValidationResult()

    # Validate individually
    before_result = validate_snapshot(before, min_samples=min_samples)
    after_result = validate_snapshot(after, min_samples=min_samples)

    for e in before_result.errors:
        result.add_error(f"[before] {e}")
    for e in after_result.errors:
        result.add_error(f"[after] {e}")
    for w in before_result.warnings:
        result.add_warning(f"[before] {w}")
    for w in after_result.warnings:
        result.add_warning(f"[after] {w}")

    # Check overlap
    common = set(before.metric_names) & set(after.metric_names)
    if len(common) < 2:
        result.add_error(
            f"Need at least 2 common metrics between snapshots, got {len(common)}"
        )
    elif len(common) < len(before.metric_names) or len(common) < len(after.metric_names):
        before_only = set(before.metric_names) - common
        after_only = set(after.metric_names) - common
        if before_only:
            result.add_warning(f"Metrics only in before: {sorted(before_only)}")
        if after_only:
            result.add_warning(f"Metrics only in after: {sorted(after_only)}")

    return result


def _is_finite(value: float) -> bool:
    """Check if a value is finite (not NaN, inf)."""
    try:
        import math
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
