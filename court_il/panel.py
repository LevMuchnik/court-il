"""Time-series and panel data construction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from court_il.dataset import CourtDataset


def _period_col(
    df: pd.DataFrame, time_col: str, freq: str
) -> pd.Series:
    """Create a period column from a datetime column."""
    dt = pd.to_datetime(df[time_col], errors="coerce")
    return dt.dt.to_period(freq)


def _explode_judges(df: pd.DataFrame) -> pd.DataFrame:
    """Explode the meta_judge list column so each judge gets a separate row."""
    if "meta_judge" not in df.columns:
        return df
    exploded = df.dropna(subset=["meta_judge"]).copy()
    exploded = exploded[exploded["meta_judge"].apply(lambda x: isinstance(x, list))]
    return exploded.explode("meta_judge").rename(columns={"meta_judge": "judge_name"})


def build_judge_panel(
    ds: CourtDataset,
    *,
    freq: str = "Y",
    time_col: str = "VerdictDt",
) -> pd.DataFrame:
    """Build a judge-time panel with aggregated statistics.

    One row per (judge, period) with:
    - num_cases, num_judgments, num_decisions
    - avg_pages, pct_criminal, pct_civil
    - unique_lawyers_faced, case_duration_avg

    Args:
        ds: A CourtDataset instance.
        freq: Pandas frequency string ('Y', 'Q', 'M').
        time_col: DateTime column to use as time index.
    """
    df = ds.df.copy()

    if time_col not in df.columns:
        raise ValueError(f"Column '{time_col}' not found in dataset")

    exploded = _explode_judges(df)
    if len(exploded) == 0:
        return pd.DataFrame()

    exploded["_period"] = _period_col(exploded, time_col, freq)
    exploded = exploded.dropna(subset=["_period"])

    grouped = exploded.groupby(["judge_name", "_period"])

    result = grouped.agg(
        num_cases=("case_id", "nunique"),
        num_documents=("Id", "count"),
        avg_pages=("Pages", "mean"),
    ).reset_index()

    # Count judgments vs decisions
    def _type_counts(group):
        type_col = group["Type"] if "Type" in group.columns else pd.Series()
        return pd.Series(
            {
                "num_judgments": (type_col == "פסק-דין").sum(),
                "num_decisions": (type_col == "החלטה").sum(),
            }
        )

    type_counts = grouped.apply(_type_counts, include_groups=False).reset_index()
    result = result.merge(type_counts, on=["judge_name", "_period"], how="left")

    # Criminal / civil percentages
    def _mador_pcts(group):
        if "meta_mador_nm" not in group.columns:
            return pd.Series({"pct_criminal": None, "pct_civil": None})
        total = len(group)
        if total == 0:
            return pd.Series({"pct_criminal": 0.0, "pct_civil": 0.0})
        return pd.Series(
            {
                "pct_criminal": (group["meta_mador_nm"] == "פלילי").sum() / total,
                "pct_civil": (group["meta_mador_nm"] == "אזרחי").sum() / total,
            }
        )

    mador_pcts = grouped.apply(_mador_pcts, include_groups=False).reset_index()
    result = result.merge(mador_pcts, on=["judge_name", "_period"], how="left")

    # Unique lawyers faced
    def _unique_lawyers(group):
        if "meta_lawyer_nm" not in group.columns:
            return 0
        lawyers = set()
        for val in group["meta_lawyer_nm"].dropna():
            if isinstance(val, list):
                lawyers.update(val)
        return len(lawyers)

    lawyer_counts = (
        grouped.apply(_unique_lawyers, include_groups=False)
        .reset_index()
        .rename(columns={0: "unique_lawyers_faced"})
    )
    result = result.merge(lawyer_counts, on=["judge_name", "_period"], how="left")

    # Case duration
    if "meta_case_dt" in df.columns and time_col in df.columns:
        exploded["_duration"] = (
            pd.to_datetime(exploded[time_col], errors="coerce")
            - pd.to_datetime(exploded["meta_case_dt"], errors="coerce")
        ).dt.days

        duration_avg = (
            grouped["_duration"]
            .mean()
            .reset_index()
            .rename(columns={"_duration": "case_duration_avg"})
        )
        result = result.merge(duration_avg, on=["judge_name", "_period"], how="left")

    # Rename period column
    result = result.rename(columns={"_period": "period"})
    return result


def build_court_panel(
    ds: CourtDataset,
    *,
    freq: str = "Q",
    time_col: str = "VerdictDt",
) -> pd.DataFrame:
    """Build a court-level temporal panel.

    One row per period with court-level statistics.
    """
    df = ds.df.copy()

    if time_col not in df.columns:
        raise ValueError(f"Column '{time_col}' not found in dataset")

    df["_period"] = _period_col(df, time_col, freq)
    df = df.dropna(subset=["_period"])

    grouped = df.groupby("_period")

    result = grouped.agg(
        total_documents=("Id", "count"),
        total_cases=("case_id", "nunique"),
        avg_pages=("Pages", "mean"),
    ).reset_index()

    # Type distribution
    def _type_dist(group):
        if "Type" not in group.columns:
            return pd.Series({"num_judgments": 0, "num_decisions": 0})
        return pd.Series(
            {
                "num_judgments": (group["Type"] == "פסק-דין").sum(),
                "num_decisions": (group["Type"] == "החלטה").sum(),
            }
        )

    type_dist = grouped.apply(_type_dist, include_groups=False).reset_index()
    result = result.merge(type_dist, on=["_period"], how="left")

    # Case duration
    if "meta_case_dt" in df.columns and time_col in df.columns:
        df["_duration"] = (
            pd.to_datetime(df[time_col], errors="coerce")
            - pd.to_datetime(df["meta_case_dt"], errors="coerce")
        ).dt.days
        dur = grouped["_duration"].mean().reset_index().rename(
            columns={"_duration": "avg_case_duration"}
        )
        result = result.merge(dur, on=["_period"], how="left")

    result = result.rename(columns={"_period": "period"})
    return result


def build_subject_panel(
    ds: CourtDataset,
    *,
    freq: str = "Y",
    time_col: str = "VerdictDt",
) -> pd.DataFrame:
    """Build a subject-matter panel.

    One row per (mador, period) with aggregated statistics.
    """
    df = ds.df.copy()

    if time_col not in df.columns:
        raise ValueError(f"Column '{time_col}' not found in dataset")

    if "meta_mador_nm" not in df.columns:
        return pd.DataFrame()

    df = df.dropna(subset=["meta_mador_nm"])
    df["_period"] = _period_col(df, time_col, freq)
    df = df.dropna(subset=["_period"])

    grouped = df.groupby(["meta_mador_nm", "_period"])

    result = grouped.agg(
        num_documents=("Id", "count"),
        num_cases=("case_id", "nunique"),
        avg_pages=("Pages", "mean"),
    ).reset_index()

    # Top judges per subject-period
    def _top_judges(group):
        if "meta_judge" not in group.columns:
            return ""
        judges: dict[str, int] = {}
        for val in group["meta_judge"].dropna():
            if isinstance(val, list):
                for j in val:
                    judges[j] = judges.get(j, 0) + 1
        top = sorted(judges.items(), key=lambda x: x[1], reverse=True)[:5]
        return ", ".join(j for j, _ in top)

    top_judges = (
        grouped.apply(_top_judges, include_groups=False)
        .reset_index()
        .rename(columns={0: "top_judges"})
    )
    result = result.merge(top_judges, on=["meta_mador_nm", "_period"], how="left")

    result = result.rename(columns={"meta_mador_nm": "mador", "_period": "period"})
    return result
