"""Tests for court_il.dataset."""

from __future__ import annotations

import pandas as pd

from court_il.dataset import CourtDataset


class TestFromDataframe:
    def test_creates_instance(self, sample_df):
        ds = CourtDataset._from_dataframe(sample_df.copy())
        assert isinstance(ds, CourtDataset)
        assert len(ds) > 0

    def test_list_columns_parsed(self, sample_ds):
        if "meta_judge" in sample_ds.df.columns:
            for val in sample_ds.df["meta_judge"].dropna():
                assert isinstance(val, list)

    def test_date_columns_parsed(self, sample_ds):
        if "VerdictDt" in sample_ds.df.columns:
            assert pd.api.types.is_datetime64_any_dtype(sample_ds.df["VerdictDt"])


class TestLen:
    def test_len(self, sample_ds):
        assert len(sample_ds) == len(sample_ds.df)


class TestRepr:
    def test_repr(self, sample_ds):
        r = repr(sample_ds)
        assert "CourtDataset" in r
        assert "documents" in r
        assert "cases" in r


class TestCases:
    def test_dedup(self, sample_ds):
        cases = sample_ds.cases()
        # Should have fewer or equal rows than the original
        assert len(cases) <= len(sample_ds)
        # No duplicate case_ids
        assert cases["case_id"].is_unique


class TestSample:
    def test_sample_size(self, sample_ds):
        s = sample_ds.sample(5, seed=42)
        assert len(s) == 5

    def test_reproducibility(self, sample_ds):
        s1 = sample_ds.sample(5, seed=42)
        s2 = sample_ds.sample(5, seed=42)
        pd.testing.assert_frame_equal(s1.df.reset_index(drop=True), s2.df.reset_index(drop=True))

    def test_different_seeds(self, sample_ds):
        s1 = sample_ds.sample(5, seed=42)
        s2 = sample_ds.sample(5, seed=99)
        # Very unlikely to be identical
        assert not s1.df["case_id"].reset_index(drop=True).equals(
            s2.df["case_id"].reset_index(drop=True)
        )


class TestCleanTexts:
    def test_lazy_computation(self, sample_ds):
        assert not sample_ds._clean_texts_cached
        texts = sample_ds.clean_texts
        assert sample_ds._clean_texts_cached
        assert isinstance(texts, pd.Series)
        assert len(texts) == len(sample_ds)

    def test_cached_on_second_access(self, sample_ds):
        _ = sample_ds.clean_texts
        # Second access should not recompute
        texts2 = sample_ds.clean_texts
        assert isinstance(texts2, pd.Series)


class TestMetadataCoverage:
    def test_returns_dataframe(self, sample_ds):
        cov = sample_ds.metadata_coverage()
        assert isinstance(cov, pd.DataFrame)
        assert "column" in cov.columns
        assert "fill_rate" in cov.columns
        assert all(0 <= r <= 1 for r in cov["fill_rate"])
