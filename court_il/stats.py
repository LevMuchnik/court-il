"""Statistical and econometric helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from court_il.utils import require_extra

# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MannKendallResult:
    """Result of a Mann-Kendall trend test."""

    tau: float
    p_value: float
    trend_direction: str  # "increasing", "decreasing", or "no trend"
    slope: float  # Theil-Sen slope
    intercept: float

    def __str__(self) -> str:
        return (
            f"Mann-Kendall Trend Test:\n"
            f"  tau = {self.tau:.4f}, p = {self.p_value:.4f}\n"
            f"  Trend: {self.trend_direction}\n"
            f"  Theil-Sen slope = {self.slope:.4f}"
        )

    def to_latex(self) -> str:
        return (
            f"\\begin{{tabular}}{{ll}}\n"
            f"  Kendall $\\tau$ & {self.tau:.4f} \\\\\n"
            f"  $p$-value & {self.p_value:.4f} \\\\\n"
            f"  Trend & {self.trend_direction} \\\\\n"
            f"  Theil-Sen slope & {self.slope:.4f} \\\\\n"
            f"\\end{{tabular}}"
        )


@dataclass
class GroupComparison:
    """Result of a two-group comparison."""

    mean_a: float
    mean_b: float
    t_stat: float
    p_value: float
    effect_size: float  # Cohen's d

    def __str__(self) -> str:
        return (
            f"Group Comparison:\n"
            f"  Mean A = {self.mean_a:.4f}, Mean B = {self.mean_b:.4f}\n"
            f"  t = {self.t_stat:.4f}, p = {self.p_value:.4f}\n"
            f"  Cohen's d = {self.effect_size:.4f}"
        )

    def to_latex(self) -> str:
        return (
            f"\\begin{{tabular}}{{ll}}\n"
            f"  Mean A & {self.mean_a:.4f} \\\\\n"
            f"  Mean B & {self.mean_b:.4f} \\\\\n"
            f"  $t$ & {self.t_stat:.4f} \\\\\n"
            f"  $p$ & {self.p_value:.4f} \\\\\n"
            f"  Cohen's $d$ & {self.effect_size:.4f} \\\\\n"
            f"\\end{{tabular}}"
        )


# ---------------------------------------------------------------------------
# Helper to extract DataFrame from CourtDataset or DataFrame
# ---------------------------------------------------------------------------


def _to_df(ds_or_df: Any) -> pd.DataFrame:
    if hasattr(ds_or_df, "df"):
        return ds_or_df.df
    return ds_or_df


# ---------------------------------------------------------------------------
# Statistical functions
# ---------------------------------------------------------------------------


def summary_stats(ds_or_df: Any) -> pd.DataFrame:
    """Descriptive statistics with coverage reporting.

    Returns a DataFrame with columns: column, count, missing_pct, mean, std, min, max.
    For non-numeric columns, mean/std/min/max may be None.
    """
    df = _to_df(ds_or_df)
    records = []
    for col in df.columns:
        total = len(df)
        non_null = df[col].notna().sum()
        missing_pct = 1 - (non_null / total) if total > 0 else 0

        record: dict[str, Any] = {
            "column": col,
            "count": int(non_null),
            "missing_pct": round(missing_pct, 4),
        }

        if pd.api.types.is_numeric_dtype(df[col]):
            record["mean"] = df[col].mean()
            record["std"] = df[col].std()
            record["min"] = df[col].min()
            record["max"] = df[col].max()
        else:
            # For non-numeric, compute mode
            mode_vals = df[col].mode()
            record["mode"] = mode_vals.iloc[0] if len(mode_vals) > 0 else None
            record["mean"] = None
            record["std"] = None
            record["min"] = None
            record["max"] = None

        records.append(record)
    return pd.DataFrame(records)


def trend_test(
    panel: pd.DataFrame,
    value_col: str,
    time_col: str,
) -> MannKendallResult:
    """Mann-Kendall trend test on a time series.

    Uses scipy.stats.kendalltau for the test and theilslopes for the slope.
    """
    require_extra("scipy", "stats")
    from scipy import stats

    df = panel.dropna(subset=[value_col, time_col]).sort_values(time_col)
    values = df[value_col].values
    n = len(values)

    if n < 3:
        return MannKendallResult(
            tau=0.0, p_value=1.0, trend_direction="no trend", slope=0.0, intercept=0.0
        )

    # Kendall's tau correlation with time indices
    time_idx = np.arange(n)
    tau, p_value = stats.kendalltau(time_idx, values)

    # Theil-Sen slope
    slope_result = stats.theilslopes(values, time_idx)
    slope = slope_result.slope
    intercept = slope_result.intercept

    if p_value < 0.05:
        direction = "increasing" if tau > 0 else "decreasing"
    else:
        direction = "no trend"

    return MannKendallResult(
        tau=float(tau),
        p_value=float(p_value),
        trend_direction=direction,
        slope=float(slope),
        intercept=float(intercept),
    )


def compare_groups(
    ds_or_df: Any,
    group_col: str,
    group_a: str,
    group_b: str,
    value_col: str,
) -> GroupComparison:
    """Compare two groups using a two-sample t-test with Cohen's d effect size."""
    require_extra("scipy", "stats")
    from scipy import stats

    df = _to_df(ds_or_df)
    a = df.loc[df[group_col] == group_a, value_col].dropna().values
    b = df.loc[df[group_col] == group_b, value_col].dropna().values

    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)

    # Cohen's d
    pooled_std = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    effect_size = (a.mean() - b.mean()) / pooled_std if pooled_std > 0 else 0.0

    return GroupComparison(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        t_stat=float(t_stat),
        p_value=float(p_value),
        effect_size=float(effect_size),
    )


def fixed_effects(
    panel: pd.DataFrame,
    dependent: str,
    independent: list[str],
    entity_col: str,
    time_col: str,
) -> Any:
    """Fixed-effects panel regression.

    Tries linearmodels.PanelOLS first, falls back to statsmodels OLS with dummies.
    """
    df = panel.dropna(subset=[dependent] + independent + [entity_col, time_col]).copy()

    try:
        require_extra("linearmodels", "stats")
        from linearmodels.panel import PanelOLS

        df = df.set_index([entity_col, time_col])
        y = df[dependent]
        X = df[independent]
        model = PanelOLS(y, X, entity_effects=True)
        return model.fit()
    except (ImportError, Exception):
        pass

    # Fallback: statsmodels OLS with entity dummies
    require_extra("statsmodels", "stats")
    import statsmodels.api as sm

    dummies = pd.get_dummies(df[entity_col], prefix="fe", drop_first=True)
    X = pd.concat([df[independent], dummies], axis=1).astype(float)
    X = sm.add_constant(X)
    y = df[dependent].astype(float)
    model = sm.OLS(y, X)
    return model.fit()


def difference_in_differences(
    panel: pd.DataFrame,
    dependent: str,
    treat_col: str,
    post_col: str,
    controls: list[str] | None = None,
) -> Any:
    """Difference-in-differences estimation.

    Creates an interaction term (treat * post) and runs OLS.
    """
    require_extra("statsmodels", "stats")
    import statsmodels.api as sm

    df = panel.copy()
    df["_treat"] = df[treat_col].astype(float)
    df["_post"] = df[post_col].astype(float)
    df["_treat_post"] = df["_treat"] * df["_post"]

    X_cols = ["_treat", "_post", "_treat_post"]
    if controls:
        X_cols.extend(controls)

    df = df.dropna(subset=[dependent] + X_cols)
    X = sm.add_constant(df[X_cols].astype(float))
    y = df[dependent].astype(float)
    model = sm.OLS(y, X)
    return model.fit()
