"""Tests for the score aggregation logic."""

import pytest

from moderation.pipeline.aggregator import (
    DEFAULT_THRESHOLDS,
    Thresholds,
    aggregate,
    classify_score,
)
from moderation.schemas import RiskLevel


# ---------------------------------------------------------------------------
# classify_score
# ---------------------------------------------------------------------------


class TestClassifyScore:
    """Test boundary conditions for score classification."""

    def test_low_score(self):
        assert classify_score(0.0) == RiskLevel.LOW

    def test_just_below_low_boundary(self):
        assert classify_score(0.29) == RiskLevel.LOW

    def test_exactly_at_low_boundary(self):
        assert classify_score(0.3) == RiskLevel.MEDIUM

    def test_mid_range(self):
        assert classify_score(0.45) == RiskLevel.MEDIUM

    def test_just_below_high_boundary(self):
        assert classify_score(0.59) == RiskLevel.MEDIUM

    def test_exactly_at_high_boundary(self):
        assert classify_score(0.6) == RiskLevel.HIGH

    def test_high_score(self):
        assert classify_score(0.99) == RiskLevel.HIGH

    def test_custom_thresholds(self):
        custom = Thresholds(low=0.2, high=0.8)
        assert classify_score(0.1, custom) == RiskLevel.LOW
        assert classify_score(0.5, custom) == RiskLevel.MEDIUM
        assert classify_score(0.9, custom) == RiskLevel.HIGH

    def test_zero_score(self):
        assert classify_score(0.0) == RiskLevel.LOW

    def test_one_score(self):
        assert classify_score(1.0) == RiskLevel.HIGH


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


class TestAggregate:
    def test_all_low(self):
        results = {
            "hate_speech": {"a": 0.1, "b": 0.2},
            "violence": {"c": 0.0, "d": 0.1},
        }
        agg = aggregate(results)
        assert agg["hate_speech"] == RiskLevel.LOW
        assert agg["violence"] == RiskLevel.LOW

    def test_all_high(self):
        results = {
            "hate_speech": {"a": 0.9, "b": 0.8},
            "sexual": {"c": 0.7, "d": 0.9},
        }
        agg = aggregate(results)
        assert agg["hate_speech"] == RiskLevel.HIGH
        assert agg["sexual"] == RiskLevel.HIGH

    def test_mixed_levels(self):
        results = {
            "hate_speech": {"a": 0.1, "b": 0.1},  # avg 0.1 -> low
            "violence": {"c": 0.4, "d": 0.5},      # avg 0.45 -> medium
            "sexual": {"e": 0.8, "f": 0.9},         # avg 0.85 -> high
        }
        agg = aggregate(results)
        assert agg["hate_speech"] == RiskLevel.LOW
        assert agg["violence"] == RiskLevel.MEDIUM
        assert agg["sexual"] == RiskLevel.HIGH

    def test_empty_scores_treated_as_low(self):
        results = {"model": {}}
        agg = aggregate(results)
        assert agg["model"] == RiskLevel.LOW

    def test_single_category(self):
        results = {"model": {"score": 0.5}}
        agg = aggregate(results)
        assert agg["model"] == RiskLevel.MEDIUM

    def test_custom_thresholds(self):
        custom = Thresholds(low=0.5, high=0.9)
        results = {"model": {"a": 0.6}}  # avg 0.6 -> medium with custom
        agg = aggregate(results, custom)
        assert agg["model"] == RiskLevel.MEDIUM

    def test_empty_results(self):
        agg = aggregate({})
        assert agg == {}


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


class TestThresholds:
    def test_default_values(self):
        assert DEFAULT_THRESHOLDS.low == 0.3
        assert DEFAULT_THRESHOLDS.high == 0.6

    def test_is_frozen(self):
        with pytest.raises(AttributeError):
            DEFAULT_THRESHOLDS.low = 0.5  # type: ignore[misc]
