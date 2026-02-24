"""Tests for court_il.filters."""

from __future__ import annotations

import pandas as pd

from court_il.dataset import CourtDataset
from court_il.filters import apply_filters, text_search


class TestApplyFilters:
    def test_year(self, sample_ds):
        years = sample_ds.df["Year"].dropna().unique()
        if len(years) > 0:
            y = int(years[0])
            result = sample_ds.filter(year=y)
            assert all(result.df["Year"] == y)

    def test_year_range(self, sample_ds):
        result = sample_ds.filter(year_range=(2005, 2015))
        assert all((result.df["Year"] >= 2005) & (result.df["Year"] <= 2015))

    def test_doc_type(self, sample_ds):
        types = sample_ds.df["Type"].dropna().unique()
        if len(types) > 0:
            t = types[0]
            result = sample_ds.filter(doc_type=t)
            assert all(result.df["Type"] == t)

    def test_judge_list_column(self, sample_ds):
        # Find a judge name from the data
        judges = sample_ds.df["meta_judge"].dropna()
        found_judge = None
        for val in judges:
            if isinstance(val, list) and len(val) > 0:
                found_judge = val[0]
                break
        if found_judge:
            result = sample_ds.filter(judge=found_judge)
            assert len(result) > 0

    def test_mador(self, sample_ds):
        madors = sample_ds.df["meta_mador_nm"].dropna().unique()
        if len(madors) > 0:
            m = madors[0]
            result = sample_ds.filter(mador=m)
            assert all(result.df["meta_mador_nm"] == m)

    def test_chaining(self, sample_ds):
        original_len = len(sample_ds)
        # Chain two filters
        result = sample_ds.filter(year_range=(2000, 2020)).filter(min_pages=1)
        assert len(result) <= original_len

    def test_immutability(self, sample_ds):
        original_len = len(sample_ds)
        _ = sample_ds.filter(year=9999)  # No rows match
        assert len(sample_ds) == original_len

    def test_empty_result(self, sample_ds):
        result = sample_ds.filter(year=9999)
        assert len(result) == 0


class TestTextSearch:
    def test_substring(self, sample_ds):
        _ = sample_ds.clean_texts  # Ensure clean_text exists
        # Search for a common Hebrew word
        result = sample_ds.search("בית")
        # May or may not find results depending on data
        assert isinstance(result, CourtDataset)

    def test_regex(self, sample_ds):
        _ = sample_ds.clean_texts
        result = sample_ds.search(r"\d{4}/\d{2}", regex=True)
        assert isinstance(result, CourtDataset)
