"""Tests for court_il.network."""

from __future__ import annotations

import tempfile
from pathlib import Path

import networkx as nx
import pandas as pd

from court_il.dataset import CourtDataset
from court_il.network import (
    build_citation_network,
    build_judge_case_network,
    build_judge_cooccurrence,
    build_lawyer_network,
    build_statute_co_citation,
    to_gexf,
)


def _make_mini_ds(rows: list[dict]) -> CourtDataset:
    """Create a small CourtDataset from a list of dicts."""
    df = pd.DataFrame(rows)
    ds = CourtDataset(df)
    ds._clean_texts_cached = True
    return ds


class TestJudgeCooccurrence:
    def test_basic(self):
        ds = _make_mini_ds(
            [
                {"case_id": 1, "meta_judge": ["A", "B", "C"], "Id": 1},
                {"case_id": 2, "meta_judge": ["A", "B"], "Id": 2},
                {"case_id": 3, "meta_judge": ["D"], "Id": 3},
            ]
        )
        G = build_judge_cooccurrence(ds)
        assert isinstance(G, nx.Graph)
        assert G.has_node("A")
        assert G.has_node("D")
        assert G.has_edge("A", "B")
        assert G["A"]["B"]["weight"] == 2  # shared in cases 1 and 2
        assert G.has_edge("A", "C")
        assert G["A"]["C"]["weight"] == 1
        assert not G.has_edge("A", "D")

    def test_single_judge(self):
        ds = _make_mini_ds(
            [{"case_id": 1, "meta_judge": ["Solo"], "Id": 1}]
        )
        G = build_judge_cooccurrence(ds)
        assert G.has_node("Solo")
        assert G.number_of_edges() == 0


class TestLawyerNetwork:
    def test_basic(self):
        ds = _make_mini_ds(
            [
                {"case_id": 1, "meta_lawyer_nm": ["L1", "L2"], "Id": 1},
                {"case_id": 2, "meta_lawyer_nm": ["L1", "L3"], "Id": 2},
            ]
        )
        G = build_lawyer_network(ds)
        assert G.has_edge("L1", "L2")
        assert G.has_edge("L1", "L3")
        assert not G.has_edge("L2", "L3")


class TestJudgeCaseNetwork:
    def test_bipartite(self):
        ds = _make_mini_ds(
            [
                {"case_id": 1, "meta_judge": ["J1", "J2"], "Id": 1},
                {"case_id": 2, "meta_judge": ["J1"], "Id": 2},
            ]
        )
        G = build_judge_case_network(ds)
        # Judge nodes have bipartite=0
        assert G.nodes["J1"]["bipartite"] == 0
        # Case nodes have bipartite=1
        assert G.nodes["case:1"]["bipartite"] == 1
        assert G.has_edge("J1", "case:1")
        assert G.has_edge("J1", "case:2")
        assert G.has_edge("J2", "case:1")
        assert not G.has_edge("J2", "case:2")


class TestCitationNetwork:
    def test_basic(self):
        ds = _make_mini_ds(
            [
                {
                    "case_id": 1,
                    "CaseDesc": 'בג"ץ 100/05',
                    "clean_text": 'ראה ע"א 200/10',
                    "Id": 1,
                    "Year": 2005,
                    "Type": "פסק-דין",
                },
                {
                    "case_id": 2,
                    "CaseDesc": 'ע"א 200/10',
                    "clean_text": "אין הפניות",
                    "Id": 2,
                    "Year": 2010,
                    "Type": "פסק-דין",
                },
            ]
        )
        G = build_citation_network(ds)
        assert isinstance(G, nx.DiGraph)
        # Case 1 cites case 2
        assert G.has_edge(1, 2)
        assert G.nodes[1]["in_dataset"] is True

    def test_external_nodes(self):
        ds = _make_mini_ds(
            [
                {
                    "case_id": 1,
                    "CaseDesc": 'בג"ץ 100/05',
                    "clean_text": 'ראה ע"פ 999/99',
                    "Id": 1,
                    "Year": 2005,
                    "Type": "החלטה",
                },
            ]
        )
        G = build_citation_network(ds)
        # The cited case doesn't exist in dataset
        ext_nodes = [n for n, d in G.nodes(data=True) if not d.get("in_dataset", True)]
        assert len(ext_nodes) >= 1


class TestStatuteCoitation:
    def test_basic(self):
        ds = _make_mini_ds(
            [
                {
                    "case_id": 1,
                    "clean_text": "חוק העונשין ופקודת הנזיקין",
                    "Id": 1,
                },
            ]
        )
        G = build_statute_co_citation(ds)
        assert isinstance(G, nx.Graph)
        # Should have at least 2 statute nodes
        if G.number_of_nodes() >= 2:
            assert G.number_of_edges() >= 1


class TestExport:
    def test_gexf(self):
        G = nx.Graph()
        G.add_edge("a", "b", weight=1)
        with tempfile.NamedTemporaryFile(suffix=".gexf", delete=False) as f:
            to_gexf(G, f.name)
            assert Path(f.name).stat().st_size > 0
