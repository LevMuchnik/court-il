"""Tests for court_il.stats."""

from __future__ import annotations

import numpy as np
import pandas as pd

from court_il.stats import (
    GroupComparison,
    MannKendallResult,
    compare_groups,
    difference_in_differences,
    fixed_effects,
    summary_stats,
    trend_test,
)


class TestSummaryStats:
    def test_shape(self, sample_ds):
        result = summary_stats(sample_ds)
        assert isinstance(result, pd.DataFrame)
        assert "column" in result.columns
        assert "count" in result.columns
        assert "missing_pct" in result.columns
        assert len(result) == len(sample_ds.df.columns)

    def test_accepts_dataframe(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", None]})
        result = summary_stats(df)
        assert len(result) == 2


class TestTrendTest:
    def test_increasing_trend(self):
        panel = pd.DataFrame(
            {"time": range(20), "value": [i + np.random.randn() * 0.1 for i in range(20)]}
        )
        result = trend_test(panel, value_col="value", time_col="time")
        assert isinstance(result, MannKendallResult)
        assert result.trend_direction == "increasing"
        assert result.p_value < 0.05
        assert result.slope > 0

    def test_no_trend(self):
        np.random.seed(42)
        panel = pd.DataFrame(
            {"time": range(10), "value": np.random.randn(10) * 0.001}
        )
        result = trend_test(panel, value_col="value", time_col="time")
        assert isinstance(result, MannKendallResult)

    def test_str_representation(self):
        result = MannKendallResult(
            tau=0.5, p_value=0.01, trend_direction="increasing", slope=1.0, intercept=0.0
        )
        s = str(result)
        assert "Mann-Kendall" in s
        assert "increasing" in s

    def test_to_latex(self):
        result = MannKendallResult(
            tau=0.5, p_value=0.01, trend_direction="increasing", slope=1.0, intercept=0.0
        )
        latex = result.to_latex()
        assert "tabular" in latex


class TestCompareGroups:
    def test_different_groups(self):
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "group": ["A"] * 50 + ["B"] * 50,
                "value": list(np.random.normal(10, 1, 50))
                + list(np.random.normal(15, 1, 50)),
            }
        )
        result = compare_groups(df, "group", "A", "B", "value")
        assert isinstance(result, GroupComparison)
        assert result.p_value < 0.05
        assert abs(result.effect_size) > 1  # Large effect

    def test_equal_groups(self):
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "group": ["A"] * 50 + ["B"] * 50,
                "value": list(np.random.normal(10, 1, 100)),
            }
        )
        result = compare_groups(df, "group", "A", "B", "value")
        assert result.p_value > 0.01  # Not significantly different

    def test_str_and_latex(self):
        result = GroupComparison(
            mean_a=10.0, mean_b=15.0, t_stat=-5.0, p_value=0.001, effect_size=2.0
        )
        assert "Group Comparison" in str(result)
        assert "tabular" in result.to_latex()


class TestFixedEffects:
    def test_synthetic_panel(self):
        np.random.seed(42)
        entities = ["A", "B", "C"] * 10
        times = list(range(10)) * 3
        df = pd.DataFrame(
            {
                "entity": entities,
                "time": times,
                "x": np.random.randn(30),
                "y": np.random.randn(30),
            }
        )
        result = fixed_effects(
            df,
            dependent="y",
            independent=["x"],
            entity_col="entity",
            time_col="time",
        )
        assert hasattr(result, "summary")


class TestDiD:
    def test_synthetic(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame(
            {
                "treat": [True] * (n // 2) + [False] * (n // 2),
                "post": ([False] * (n // 4) + [True] * (n // 4)) * 2,
                "y": np.random.randn(n),
            }
        )
        result = difference_in_differences(
            df, dependent="y", treat_col="treat", post_col="post"
        )
        assert hasattr(result, "summary")
        # Check the interaction term exists in params
        assert "_treat_post" in result.params.index
