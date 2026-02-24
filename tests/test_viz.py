"""Tests for court_il.viz."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import pytest

from court_il.dataset import CourtDataset
from court_il.viz import (
    _PlotAccessor,
    plot_cases_over_time,
    plot_judge_activity,
    plot_mador_breakdown,
    plot_network_graph,
    plot_type_distribution,
    setup_hebrew_fonts,
)


@pytest.fixture()
def mini_ds():
    df = pd.DataFrame(
        {
            "case_id": [1, 2, 3, 4],
            "Id": [1, 2, 3, 4],
            "VerdictDt": pd.to_datetime(
                ["2020-01-01", "2020-06-15", "2021-03-10", "2021-09-01"]
            ),
            "Year": [2020, 2020, 2021, 2021],
            "Type": ["פסק-דין", "החלטה", "פסק-דין", "החלטה"],
            "Pages": [10, 5, 15, 8],
            "meta_judge": [["A", "B"], ["A", "C"], ["B"], ["C", "A"]],
            "meta_mador_nm": ["פלילי", "אזרחי", "פלילי", "אזרחי"],
        }
    )
    ds = CourtDataset(df)
    ds._clean_texts_cached = True
    return ds


class TestSetupHebrewFonts:
    def test_does_not_raise(self):
        setup_hebrew_fonts()

    def test_with_explicit_font(self):
        setup_hebrew_fonts("NonExistentFont12345")
        # Should not raise, just log warning


class TestPlotCasesOverTime:
    def test_returns_figure(self, mini_ds):
        fig = plot_cases_over_time(mini_ds)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_by_parameter(self, mini_ds):
        fig = plot_cases_over_time(mini_ds, by="Type")
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_custom_ax(self, mini_ds):
        fig, ax = plt.subplots()
        result = plot_cases_over_time(mini_ds, ax=ax)
        assert result is fig
        plt.close(fig)


class TestPlotTypeDistribution:
    def test_returns_figure(self, mini_ds):
        fig = plot_type_distribution(mini_ds)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)


class TestPlotJudgeActivity:
    def test_returns_figure(self, mini_ds):
        fig = plot_judge_activity(mini_ds, top_n=5)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)


class TestPlotNetworkGraph:
    def test_returns_figure(self):
        G = nx.karate_club_graph()
        fig = plot_network_graph(G, max_nodes=10)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_min_degree(self):
        G = nx.karate_club_graph()
        fig = plot_network_graph(G, min_degree=5)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_empty_graph(self):
        G = nx.Graph()
        fig = plot_network_graph(G)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)


class TestPlotMadorBreakdown:
    def test_returns_figure(self, mini_ds):
        fig = plot_mador_breakdown(mini_ds)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)


class TestPlotAccessor:
    def test_accessor_wiring(self, mini_ds):
        accessor = _PlotAccessor(mini_ds)
        assert hasattr(accessor, "cases_over_time")
        assert hasattr(accessor, "type_distribution")
        assert hasattr(accessor, "judge_activity")
        assert hasattr(accessor, "network")
        assert hasattr(accessor, "citation_heatmap")
        assert hasattr(accessor, "mador_breakdown")

    def test_accessor_via_ds(self, mini_ds):
        fig = mini_ds.plot.type_distribution()
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)
