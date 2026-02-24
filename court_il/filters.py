"""Chainable query and filter helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from court_il.utils import parse_date


def _filter_list_column(df: pd.DataFrame, col: str, query: str) -> pd.Series:
    """Check if any element in a parsed list column contains the query substring."""

    def _matches(val: Any) -> bool:
        if not isinstance(val, list):
            return False
        return any(query in str(item) for item in val)

    return df[col].apply(_matches)


def apply_filters(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Apply multiple filters to a DataFrame, returning the filtered result.

    Supported keyword arguments:
        doc_type: str — filter by Type column
        year: int — filter by Year column
        year_range: tuple[int, int] — inclusive year range
        verdict_after: str/date — VerdictDt >= date
        verdict_before: str/date — VerdictDt <= date
        judge: str — substring match in meta_judge list
        lawyer: str — substring match in meta_lawyer_nm list
        party: str — substring match in meta_side_nm list
        mador: str — filter by meta_mador_nm
        inyan: str — filter by meta_inyan_nm
        technical: bool — filter by Technical column
        min_pages: int — Pages >= value
        max_pages: int — Pages <= value
    """
    mask = pd.Series(True, index=df.index)

    if "doc_type" in kwargs and kwargs["doc_type"] is not None:
        if "Type" in df.columns:
            mask &= df["Type"] == kwargs["doc_type"]

    if "year" in kwargs and kwargs["year"] is not None:
        if "Year" in df.columns:
            mask &= df["Year"] == kwargs["year"]

    if "year_range" in kwargs and kwargs["year_range"] is not None:
        if "Year" in df.columns:
            lo, hi = kwargs["year_range"]
            mask &= (df["Year"] >= lo) & (df["Year"] <= hi)

    if "verdict_after" in kwargs and kwargs["verdict_after"] is not None:
        ts = parse_date(kwargs["verdict_after"])
        if ts is not None and "VerdictDt" in df.columns:
            mask &= df["VerdictDt"] >= ts

    if "verdict_before" in kwargs and kwargs["verdict_before"] is not None:
        ts = parse_date(kwargs["verdict_before"])
        if ts is not None and "VerdictDt" in df.columns:
            mask &= df["VerdictDt"] <= ts

    if "judge" in kwargs and kwargs["judge"] is not None:
        if "meta_judge" in df.columns:
            mask &= _filter_list_column(df, "meta_judge", kwargs["judge"])

    if "lawyer" in kwargs and kwargs["lawyer"] is not None:
        if "meta_lawyer_nm" in df.columns:
            mask &= _filter_list_column(df, "meta_lawyer_nm", kwargs["lawyer"])

    if "party" in kwargs and kwargs["party"] is not None:
        if "meta_side_nm" in df.columns:
            mask &= _filter_list_column(df, "meta_side_nm", kwargs["party"])

    if "mador" in kwargs and kwargs["mador"] is not None:
        if "meta_mador_nm" in df.columns:
            mask &= df["meta_mador_nm"] == kwargs["mador"]

    if "inyan" in kwargs and kwargs["inyan"] is not None:
        if "meta_inyan_nm" in df.columns:
            mask &= df["meta_inyan_nm"] == kwargs["inyan"]

    if "technical" in kwargs and kwargs["technical"] is not None:
        if "Technical" in df.columns:
            mask &= df["Technical"] == kwargs["technical"]

    if "min_pages" in kwargs and kwargs["min_pages"] is not None:
        if "Pages" in df.columns:
            mask &= df["Pages"] >= kwargs["min_pages"]

    if "max_pages" in kwargs and kwargs["max_pages"] is not None:
        if "Pages" in df.columns:
            mask &= df["Pages"] <= kwargs["max_pages"]

    return df.loc[mask].copy()


def text_search(df: pd.DataFrame, query: str, *, regex: bool = False) -> pd.DataFrame:
    """Search for text in the clean_text column.

    Args:
        df: DataFrame with a 'clean_text' column.
        query: Substring or regex pattern to match.
        regex: If True, treat query as a regex pattern.

    Returns:
        Filtered DataFrame with matching rows.
    """
    if "clean_text" not in df.columns:
        raise ValueError(
            "DataFrame has no 'clean_text' column. "
            "Access ds.clean_texts first to compute clean text."
        )
    mask = df["clean_text"].str.contains(query, regex=regex, na=False)
    return df.loc[mask].copy()
