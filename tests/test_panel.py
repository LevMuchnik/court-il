"""Tests for court_il.panel."""

from __future__ import annotations

import pandas as pd
import pytest

from court_il.dataset import CourtDataset
from court_il.panel import build_court_panel, build_judge_panel, build_subject_panel


def _make_ds(rows: list[dict]) -> CourtDataset:
    df = pd.DataFrame(rows)
    if "VerdictDt" in df.columns:
        df["VerdictDt"] = pd.to_datetime(df["VerdictDt"])
    if "meta_case_dt" in df.columns:
        df["meta_case_dt"] = pd.to_datetime(df["meta_case_dt"])
    return CourtDataset(df)


_ROWS = [
    {
        "case_id": 1,
        "Id": 1,
        "meta_judge": ["A", "B"],
        "meta_lawyer_nm": ["L1", "L2"],
        "meta_mador_nm": "פלילי",
        "Type": "פסק-דין",
        "Pages": 10,
        "VerdictDt": "2020-03-15",
        "meta_case_dt": "2019-01-01",
    },
    {
        "case_id": 2,
        "Id": 2,
        "meta_judge": ["A", "C"],
        "meta_lawyer_nm": ["L3"],
        "meta_mador_nm": "אזרחי",
        "Type": "החלטה",
        "Pages": 5,
        "VerdictDt": "2020-06-20",
        "meta_case_dt": "2020-01-10",
    },
    {
        "case_id": 3,
        "Id": 3,
        "meta_judge": ["B"],
        "meta_lawyer_nm": ["L1"],
        "meta_mador_nm": "פלילי",
        "Type": "פסק-דין",
        "Pages": 20,
        "VerdictDt": "2021-01-10",
        "meta_case_dt": "2020-06-01",
    },
]


class TestJudgePanel:
    def test_shape_and_columns(self):
        ds = _make_ds(_ROWS)
        panel = build_judge_panel(ds, freq="Y")
        assert isinstance(panel, pd.DataFrame)
        assert "judge_name" in panel.columns
        assert "period" in panel.columns
        assert "num_cases" in panel.columns
        assert "avg_pages" in panel.columns

    def test_judge_explosion(self):
        ds = _make_ds(_ROWS)
        panel = build_judge_panel(ds, freq="Y")
        # Judge A appears in 2 docs in 2020
        a_2020 = panel[(panel["judge_name"] == "A") & (panel["period"].astype(str).str.startswith("2020"))]
        assert len(a_2020) == 1
        assert a_2020.iloc[0]["num_cases"] >= 1

    def test_quarterly_freq(self):
        ds = _make_ds(_ROWS)
        panel = build_judge_panel(ds, freq="Q")
        assert "period" in panel.columns
        assert len(panel) >= 1

    def test_case_duration_nonneg(self):
        ds = _make_ds(_ROWS)
        panel = build_judge_panel(ds, freq="Y")
        if "case_duration_avg" in panel.columns:
            valid = panel["case_duration_avg"].dropna()
            assert (valid >= 0).all()


class TestCourtPanel:
    def test_shape(self):
        ds = _make_ds(_ROWS)
        panel = build_court_panel(ds, freq="Q")
        assert isinstance(panel, pd.DataFrame)
        assert "period" in panel.columns
        assert "total_cases" in panel.columns

    def test_period_values(self):
        ds = _make_ds(_ROWS)
        panel = build_court_panel(ds, freq="Y")
        # Should have 2020 and 2021
        periods = panel["period"].astype(str).tolist()
        assert any("2020" in p for p in periods)
        assert any("2021" in p for p in periods)


class TestSubjectPanel:
    def test_shape(self):
        ds = _make_ds(_ROWS)
        panel = build_subject_panel(ds, freq="Y")
        assert isinstance(panel, pd.DataFrame)
        assert "mador" in panel.columns
        assert "period" in panel.columns

    def test_mador_values(self):
        ds = _make_ds(_ROWS)
        panel = build_subject_panel(ds, freq="Y")
        madors = panel["mador"].unique()
        assert "פלילי" in madors
        assert "אזרחי" in madors


class TestSampleData:
    def test_judge_panel_on_sample(self, sample_ds):
        panel = build_judge_panel(sample_ds, freq="Y")
        assert isinstance(panel, pd.DataFrame)

    def test_court_panel_on_sample(self, sample_ds):
        panel = build_court_panel(sample_ds, freq="Q")
        assert isinstance(panel, pd.DataFrame)
