"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "docs" / "sample_cases_all.csv"


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    """Load the 100-row sample CSV as a raw DataFrame."""
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture()
def sample_ds(sample_df: pd.DataFrame):
    """Return a CourtDataset built from the sample CSV."""
    from court_il.dataset import CourtDataset

    return CourtDataset._from_dataframe(sample_df.copy())
