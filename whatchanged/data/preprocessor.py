"""Data preprocessing — normalisation, missing value handling."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from whatchanged.data.loader import Snapshot

logger = logging.getLogger(__name__)


def preprocess_snapshot(
    snapshot: Snapshot,
    *,
    normalise: bool = True,
    fill_missing: str = "interpolate",
    remove_constant: bool = True,
) -> Snapshot:
    """
    Preprocess a snapshot for causal discovery.

    Args:
        snapshot: Raw snapshot
        normalise: Z-score normalise metrics
        fill_missing: How to handle NaN — 'interpolate', 'drop', 'mean'
        remove_constant: Remove columns with zero variance
    """
    df = snapshot.to_dataframe()
    original_cols = list(df.columns)

    # Handle missing values
    if df.isnull().any().any():
        n_missing = df.isnull().sum().sum()
        logger.info("Handling %d missing values using strategy='%s'", n_missing, fill_missing)
        if fill_missing == "interpolate":
            df = df.interpolate(method="linear", limit_direction="both")
            df = df.ffill().bfill()  # fill any remaining edge NaNs
        elif fill_missing == "drop":
            df = df.dropna()
        elif fill_missing == "mean":
            df = df.fillna(df.mean())
        else:
            raise ValueError(f"Unknown fill_missing strategy: {fill_missing}")

    # Remove constant columns (zero variance → useless for discovery)
    if remove_constant:
        variance = df.var()
        constant_cols = variance[variance < 1e-12].index.tolist()
        if constant_cols:
            logger.info("Removing %d constant columns: %s", len(constant_cols), constant_cols)
            df = df.drop(columns=constant_cols)

    # Z-score normalisation
    if normalise and len(df) > 1:
        mean = df.mean()
        std = df.std().replace(0, 1)  # avoid division by zero
        df = (df - mean) / std
        logger.info("Z-score normalised %d columns", len(df.columns))

    # Rebuild snapshot
    metrics = {col: df[col].tolist() for col in df.columns}
    dropped = set(original_cols) - set(df.columns)
    if dropped:
        logger.info("Dropped columns: %s", dropped)

    return Snapshot(
        metrics=metrics,
        metadata=snapshot.metadata,
        context=snapshot.context,
        timestamp=snapshot.timestamp,
    )


def align_snapshots(before: Snapshot, after: Snapshot) -> tuple[Snapshot, Snapshot]:
    """
    Ensure both snapshots have the same set of metric columns.

    Metrics that appear in only one snapshot are dropped with a warning.
    """
    common = sorted(set(before.metric_names) & set(after.metric_names))
    before_only = set(before.metric_names) - set(common)
    after_only = set(after.metric_names) - set(common)

    if before_only:
        logger.warning("Metrics only in 'before' (dropped): %s", sorted(before_only))
    if after_only:
        logger.warning("Metrics only in 'after' (dropped): %s", sorted(after_only))

    if not common:
        raise ValueError("No common metrics between before and after snapshots")

    aligned_before = Snapshot(
        metrics={k: before.metrics[k] for k in common},
        metadata=before.metadata,
        context=before.context,
        timestamp=before.timestamp,
    )
    aligned_after = Snapshot(
        metrics={k: after.metrics[k] for k in common},
        metadata=after.metadata,
        context=after.context,
        timestamp=after.timestamp,
    )

    logger.info("Aligned snapshots: %d common metrics", len(common))
    return aligned_before, aligned_after
