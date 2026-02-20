"""Data loading — CSV / JSON → Snapshot objects."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Snapshot:
    """A single system state observation — before or after a change."""

    metrics: dict[str, list[float]]  # metric_name → list of observations
    metadata: dict[str, Any] = field(default_factory=dict)
    context: str | None = None
    timestamp: datetime | None = None

    @property
    def metric_names(self) -> list[str]:
        return sorted(self.metrics.keys())

    @property
    def num_observations(self) -> int:
        if not self.metrics:
            return 0
        return len(next(iter(self.metrics.values())))

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to a pandas DataFrame (columns = metric names)."""
        return pd.DataFrame(self.metrics)


def load_snapshot(path: str | Path, context: str | None = None) -> Snapshot:
    """
    Load a snapshot from a CSV or JSON file.

    Supports:
      - Wide CSV: columns are metric names, rows are observations
      - Long CSV: columns = metric_name, value, [timestamp], [metadata]
      - JSON: {"metrics": {...}, "metadata": {...}, "context": "..."}
      - JSON with a list of records
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _load_csv(path, context)
    elif suffix == ".json":
        return _load_json(path, context)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .csv or .json")


def _load_csv(path: Path, context: str | None) -> Snapshot:
    """Load a CSV file as a Snapshot."""
    df = pd.read_csv(path)
    logger.info("Loaded CSV: %d rows × %d columns from %s", len(df), len(df.columns), path.name)

    # Detect long format: has 'metric_name' and 'value' columns
    if {"metric_name", "value"}.issubset(df.columns):
        return _parse_long_csv(df, context)

    # Wide format: try to use only numeric columns as metrics
    return _parse_wide_csv(df, context)


def _parse_long_csv(df: pd.DataFrame, context: str | None) -> Snapshot:
    """Parse long-format CSV (metric_name, value, ...)."""
    metrics: dict[str, list[float]] = {}
    for name, group in df.groupby("metric_name"):
        metrics[str(name)] = group["value"].astype(float).tolist()

    metadata: dict[str, Any] = {}
    if "metadata" in df.columns:
        # Parse first non-null metadata entry
        first_meta = df["metadata"].dropna().iloc[0] if not df["metadata"].dropna().empty else None
        if first_meta and isinstance(first_meta, str):
            for pair in first_meta.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    metadata[k.strip()] = v.strip()

    ts = None
    if "timestamp" in df.columns:
        try:
            ts = pd.to_datetime(df["timestamp"].iloc[0])
            ts = ts.to_pydatetime()
        except Exception:
            pass

    return Snapshot(metrics=metrics, metadata=metadata, context=context, timestamp=ts)


def _parse_wide_csv(df: pd.DataFrame, context: str | None) -> Snapshot:
    """Parse wide-format CSV (columns = metrics, rows = observations)."""
    # Exclude known non-metric columns
    exclude = {"timestamp", "time", "date", "metadata", "context", "id", "index"}
    numeric_cols = [c for c in df.select_dtypes(include="number").columns if c.lower() not in exclude]

    if not numeric_cols:
        raise ValueError("No numeric columns found in CSV. Cannot extract metrics.")

    metrics = {col: df[col].astype(float).tolist() for col in numeric_cols}

    ts = None
    for ts_col in ("timestamp", "time", "date"):
        if ts_col in df.columns:
            try:
                ts = pd.to_datetime(df[ts_col].iloc[0]).to_pydatetime()
            except Exception:
                pass
            break

    return Snapshot(metrics=metrics, context=context, timestamp=ts)


def _load_json(path: Path, context: str | None) -> Snapshot:
    """Load a JSON file as a Snapshot."""
    with open(path) as f:
        data = json.load(f)

    if isinstance(data, list):
        # List of records: [{"metric1": val, "metric2": val}, ...]
        df = pd.DataFrame(data)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        metrics = {col: df[col].astype(float).tolist() for col in numeric_cols}
        return Snapshot(metrics=metrics, context=context)

    if isinstance(data, dict):
        # Structured format
        if "metrics" in data:
            raw_metrics = data["metrics"]
            # Could be {"metric": value} or {"metric": [values]}
            metrics: dict[str, list[float]] = {}
            for k, v in raw_metrics.items():
                metrics[k] = [float(x) for x in v] if isinstance(v, list) else [float(v)]
            return Snapshot(
                metrics=metrics,
                metadata=data.get("metadata", {}),
                context=context or data.get("context"),
                timestamp=_parse_timestamp(data.get("timestamp")),
            )
        # Flat dict: {"metric1": [values], ...}
        metrics = {}
        for k, v in data.items():
            if k in ("metadata", "context", "timestamp"):
                continue
            if isinstance(v, list):
                metrics[k] = [float(x) for x in v]
            elif isinstance(v, (int, float)):
                metrics[k] = [float(v)]
        if metrics:
            return Snapshot(metrics=metrics, context=context)

    raise ValueError(f"Cannot parse JSON file: {path}")


def _parse_timestamp(value: Any) -> datetime | None:
    """Best-effort timestamp parsing."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return pd.to_datetime(value).to_pydatetime()
    except Exception:
        return None
