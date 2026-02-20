"""Tests for attribution engine."""

from __future__ import annotations

import numpy as np
import pytest

from whatchanged.data.loader import Snapshot
from whatchanged.data.preprocessor import preprocess_snapshot, align_snapshots
from whatchanged.data.validator import validate_snapshot, validate_pair
from whatchanged.attribution.engine import run_attribution, _compute_metric_changes
from whatchanged.attribution.pathfinding import (
    find_upstream_breaks,
    find_downstream_metrics,
    trace_causal_path,
    compute_path_strength,
)
from whatchanged.attribution.ranking import rank_breaks, find_minimal_attribution_set
from whatchanged.config import DiscoveryAlgorithm


class TestDataLoader:
    """Tests for data loading and preprocessing."""

    def test_snapshot_properties(self, simple_snapshot_before):
        assert simple_snapshot_before.num_observations == 50
        assert len(simple_snapshot_before.metric_names) == 3
        assert "cpu_usage" in simple_snapshot_before.metric_names

    def test_snapshot_to_dataframe(self, simple_snapshot_before):
        df = simple_snapshot_before.to_dataframe()
        assert df.shape == (50, 3)

    def test_preprocess_normalisation(self, simple_snapshot_before):
        proc = preprocess_snapshot(simple_snapshot_before, normalise=True)
        df = proc.to_dataframe()
        # Z-scored data should have mean ≈ 0
        for col in df.columns:
            assert abs(df[col].mean()) < 0.1

    def test_align_snapshots(self, simple_snapshot_before, simple_snapshot_after):
        before, after = align_snapshots(simple_snapshot_before, simple_snapshot_after)
        assert before.metric_names == after.metric_names


class TestValidation:
    """Tests for data validation."""

    def test_valid_snapshot(self, simple_snapshot_before):
        result = validate_snapshot(simple_snapshot_before, min_samples=10)
        assert result.is_valid

    def test_too_few_samples(self):
        snap = Snapshot(metrics={"a": [1, 2], "b": [3, 4]})
        result = validate_snapshot(snap, min_samples=20)
        assert not result.is_valid

    def test_too_few_metrics(self):
        snap = Snapshot(metrics={"a": list(range(30))})
        result = validate_snapshot(snap, min_metrics=2)
        assert not result.is_valid

    def test_valid_pair(self, simple_snapshot_before, simple_snapshot_after):
        result = validate_pair(simple_snapshot_before, simple_snapshot_after, min_samples=10)
        assert result.is_valid


class TestPathfinding:
    """Tests for causal path traversal."""

    def test_find_upstream_breaks(self, graph_after, sample_breaks):
        upstream = find_upstream_breaks("error_rate", graph_after, sample_breaks)
        assert len(upstream) > 0

    def test_find_downstream_metrics(self, graph_after):
        downstream = find_downstream_metrics(
            "queue_depth", graph_after, ["error_rate", "latency"]
        )
        assert "error_rate" in downstream

    def test_trace_path(self, graph_before):
        paths = trace_causal_path("cpu_usage", "error_rate", graph_before)
        assert paths is not None
        assert len(paths) >= 1
        assert paths[0][0] == "cpu_usage"
        assert paths[0][-1] == "error_rate"

    def test_compute_path_strength(self, graph_before):
        paths = trace_causal_path("cpu_usage", "error_rate", graph_before)
        assert paths
        strength = compute_path_strength(paths[0], graph_before)
        assert 0 < strength < 1


class TestRanking:
    """Tests for break ranking and minimal set."""

    def test_rank_breaks(self, sample_breaks, graph_after):
        ranked = rank_breaks(sample_breaks, graph_after, ["error_rate", "latency"])
        assert len(ranked) == len(sample_breaks)
        # First ranked should have highest impact
        if len(ranked) > 1:
            assert ranked[0].impact_score >= ranked[-1].impact_score

    def test_minimal_attribution_set(self, sample_breaks, graph_after):
        ranked = rank_breaks(sample_breaks, graph_after, ["error_rate"])
        minimal = find_minimal_attribution_set(ranked, ["error_rate"])
        assert len(minimal) >= 1


class TestMetricChanges:
    """Tests for metric change detection."""

    def test_detect_significant_changes(self):
        before = Snapshot(metrics={
            "a": [1.0] * 30,
            "b": [0.5] * 30,
        })
        after = Snapshot(metrics={
            "a": [2.0] * 30,  # doubled
            "b": [0.5] * 30,  # unchanged
        })
        changes = _compute_metric_changes(before, after, threshold=0.1)
        assert len(changes) == 1
        assert changes[0].name == "a"
        assert changes[0].pct_change == 100.0


class TestEndToEnd:
    """End-to-end attribution pipeline tests."""

    def test_full_pipeline(self, simple_snapshot_before, simple_snapshot_after):
        report = run_attribution(
            simple_snapshot_before,
            simple_snapshot_after,
            algorithm=DiscoveryAlgorithm.PC,
            alpha=0.05,
            min_samples=5,
        )
        assert report.graph_before is not None
        assert report.graph_after is not None
        assert isinstance(report.breaks, list)
        assert isinstance(report.metric_changes, list)

    def test_report_serialisation(self, simple_snapshot_before, simple_snapshot_after, tmp_path):
        report = run_attribution(
            simple_snapshot_before,
            simple_snapshot_after,
            min_samples=5,
        )
        path = tmp_path / "report.json"
        report.save(path)
        assert path.exists()

        import json
        with open(path) as f:
            data = json.load(f)
        assert "summary" in data
        assert "breaks" in data
