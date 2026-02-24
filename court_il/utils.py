"""Shared utility helpers."""

from __future__ import annotations

import ast
import re

import pandas as pd

# Niqqud (Hebrew vowel marks) Unicode range
_NIQQUD_RE = re.compile(r"[\u0591-\u05BD\u05BF-\u05C7]")

# Hebrew-specific quote variants
_GERSHAYIM = "״"  # U+05F4
_ASCII_DOUBLE = '"'

# Case number pattern: TYPE NUMBER/YY
_CASE_NUM_RE = re.compile(
    r'([\u05D0-\u05EA"״\u05F3]{2,6})\s+(\d{1,5})\s*/\s*(\d{2,4})'
)


def parse_date(val) -> pd.Timestamp | None:
    """Coerce various date formats to pd.Timestamp, returning None on failure."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, pd.Timestamp):
        return val
    try:
        return pd.Timestamp(val)
    except Exception:
        return None


def normalize_hebrew(text: str) -> str:
    """Normalize Hebrew text: ״ → \", strip niqqud, collapse whitespace."""
    text = text.replace(_GERSHAYIM, _ASCII_DOUBLE)
    text = text.replace("\u05F3", "'")  # geresh → apostrophe
    text = _NIQQUD_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_case_number(case_desc: str) -> str:
    """Normalize a case number to canonical TYPE NUMBER/YY format.

    E.g. 'בג״ץ  1234 / 05' → 'בג"ץ 1234/05'
    """
    case_desc = case_desc.replace(_GERSHAYIM, _ASCII_DOUBLE)
    case_desc = case_desc.replace("\u05F3", "'")
    m = _CASE_NUM_RE.search(case_desc)
    if m:
        return f"{m.group(1)} {m.group(2)}/{m.group(3)}"
    return case_desc.strip()


def require_extra(package: str, extra_name: str) -> None:
    """Import guard — raises ImportError with install hint if package is missing."""
    try:
        __import__(package)
    except ImportError:
        raise ImportError(
            f"The '{package}' package is required for this feature. "
            f"Install it with: pip install court-il[{extra_name}]"
        ) from None


def safe_literal_eval(val) -> list | None:
    """Parse a string representation of a Python list, with error handling.

    - None / NaN → None
    - "['a', 'b']" → ['a', 'b']
    - "plain string" → ['plain string']
    - Malformed → ['original string']
    """
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, list):
        return val
    if not isinstance(val, str):
        return None
    val = val.strip()
    if not val:
        return None
    try:
        result = ast.literal_eval(val)
        if isinstance(result, list):
            return result
        return [str(result)]
    except (ValueError, SyntaxError):
        return [val]
