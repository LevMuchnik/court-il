"""HTML-to-text extraction and metadata list parsing."""

from __future__ import annotations

import re

import pandas as pd
from bs4 import BeautifulSoup

from court_il.utils import safe_literal_eval

# Columns that store Python list representations as strings
LIST_COLUMNS = [
    "meta_judge",
    "meta_side_nm",
    "meta_side_ty",
    "meta_lawyer_nm",
    "meta_judge_nm_first",
    "meta_judge_nm_last",
]

# Date columns to normalize
DATE_COLUMNS = ["VerdictDt", "CreatedDate", "meta_verdict_dt", "meta_case_dt"]

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")


def html_to_text(html: str | None) -> str:
    """Convert raw HTML to clean text.

    Strips all tags, style/script/meta elements; preserves paragraph structure
    via <p>/<br> → newlines; collapses whitespace.
    """
    if not html:
        return ""

    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements
    for tag in soup.find_all(["style", "script", "meta", "link"]):
        tag.decompose()

    # Insert newlines for block-level elements
    for tag in soup.find_all(["p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.insert_before("\n")

    text = soup.get_text()

    # Normalize whitespace
    text = _MULTI_SPACE_RE.sub(" ", text)
    # Collapse multiple blank lines
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def parse_meta_list(val) -> list[str] | None:
    """Parse a string representation of a Python list into an actual list."""
    return safe_literal_eval(val)


def parse_all_meta_lists(df: pd.DataFrame) -> pd.DataFrame:
    """Parse all list-as-string metadata columns in the DataFrame.

    Modifies the DataFrame in-place and returns it.
    """
    for col in LIST_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(safe_literal_eval)
    return df


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date columns to pd.Timestamp.

    Modifies the DataFrame in-place and returns it.
    """
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df
