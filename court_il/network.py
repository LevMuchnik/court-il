"""Citation and co-occurrence network construction."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import pandas as pd

from court_il.entities import extract_citations
from court_il.utils import normalize_case_number

if TYPE_CHECKING:
    from court_il.dataset import CourtDataset


def build_citation_network(
    ds: CourtDataset, *, extract_citations_first: bool = True
) -> nx.DiGraph:
    """Build a directed citation network from the dataset.

    Nodes are case_ids. Edge (A → B) means a document in case A cites case B.
    Unmatched citations become external nodes with in_dataset=False.

    Args:
        ds: A CourtDataset instance.
        extract_citations_first: If True, extracts citations from clean_text.
            Set to False if 'cited_cases' column already exists.
    """
    df = ds.df.copy()
    G = nx.DiGraph()

    # Build lookup: normalized case_desc → case_id
    case_lookup: dict[str, int] = {}
    for _, row in df.iterrows():
        case_id = row.get("case_id")
        case_desc = row.get("CaseDesc", "")
        if pd.notna(case_desc) and pd.notna(case_id):
            normalized = normalize_case_number(str(case_desc))
            case_lookup[normalized] = int(case_id)
        # Also try meta_case_nbr
        meta_nbr = row.get("meta_case_nbr", "")
        if pd.notna(meta_nbr) and pd.notna(case_id):
            normalized = normalize_case_number(str(meta_nbr))
            case_lookup[normalized] = int(case_id)

    # Add all known case_ids as nodes
    cases = df.drop_duplicates("case_id")
    for _, row in cases.iterrows():
        cid = int(row["case_id"])
        attrs = {"in_dataset": True}
        for attr in ["Year", "CaseDesc", "Type", "meta_mador_nm"]:
            if attr in row.index and pd.notna(row[attr]):
                key = attr.lower() if attr != "CaseDesc" else "case_desc"
                attrs[key] = row[attr]
        G.add_node(cid, **attrs)

    # Extract citations
    if extract_citations_first and "cited_cases" not in df.columns:
        col = "clean_text" if "clean_text" in df.columns else "text"
        df["_citations"] = df[col].apply(
            lambda x: extract_citations(str(x)) if pd.notna(x) else []
        )
    else:
        if "cited_cases" in df.columns:
            df["_citations"] = df["cited_cases"]
        else:
            df["_citations"] = pd.Series(
                [[] for _ in range(len(df))], index=df.index, dtype=object
            )

    # Build edges
    external_nodes: dict[str, str] = {}  # normalized_citation → node_id

    for _, row in df.iterrows():
        source_case_id = int(row["case_id"])
        citations = row.get("_citations", [])
        if not isinstance(citations, list):
            continue

        for ent in citations:
            cite_text = ent.text if hasattr(ent, "text") else str(ent)
            normalized = normalize_case_number(cite_text)

            if normalized in case_lookup:
                target_id = case_lookup[normalized]
                if source_case_id != target_id:
                    if G.has_edge(source_case_id, target_id):
                        G[source_case_id][target_id]["weight"] += 1
                    else:
                        G.add_edge(source_case_id, target_id, weight=1)
            else:
                # External node
                if normalized not in external_nodes:
                    ext_id = f"ext:{normalized}"
                    external_nodes[normalized] = ext_id
                    G.add_node(ext_id, in_dataset=False, case_desc=normalized)
                ext_id = external_nodes[normalized]
                if G.has_edge(source_case_id, ext_id):
                    G[source_case_id][ext_id]["weight"] += 1
                else:
                    G.add_edge(source_case_id, ext_id, weight=1)

    return G


def build_judge_cooccurrence(ds: CourtDataset) -> nx.Graph:
    """Build an undirected judge co-occurrence network.

    Nodes are judge names. Edge weight = number of shared cases.
    """
    df = ds.df
    G = nx.Graph()

    for _, row in df.iterrows():
        judges = row.get("meta_judge")
        if not isinstance(judges, list) or len(judges) < 2:
            if isinstance(judges, list) and len(judges) == 1:
                G.add_node(judges[0])
            continue

        for j in judges:
            if not G.has_node(j):
                G.add_node(j)

        for j1, j2 in combinations(judges, 2):
            if G.has_edge(j1, j2):
                G[j1][j2]["weight"] += 1
                G[j1][j2]["case_ids"].append(row.get("case_id"))
            else:
                G.add_edge(j1, j2, weight=1, case_ids=[row.get("case_id")])

    return G


def build_lawyer_network(ds: CourtDataset) -> nx.Graph:
    """Build an undirected lawyer co-occurrence network.

    Nodes are lawyer names. Edge weight = number of shared cases.
    """
    df = ds.df
    G = nx.Graph()

    for _, row in df.iterrows():
        lawyers = row.get("meta_lawyer_nm")
        if not isinstance(lawyers, list) or len(lawyers) < 2:
            if isinstance(lawyers, list) and len(lawyers) == 1:
                G.add_node(lawyers[0])
            continue

        for lw in lawyers:
            if not G.has_node(lw):
                G.add_node(lw)

        for l1, l2 in combinations(lawyers, 2):
            if G.has_edge(l1, l2):
                G[l1][l2]["weight"] += 1
            else:
                G.add_edge(l1, l2, weight=1)

    return G


def build_judge_case_network(ds: CourtDataset) -> nx.Graph:
    """Build a bipartite judge-case network.

    Nodes are judges (bipartite=0) and case_ids (bipartite=1).
    """
    df = ds.df
    G = nx.Graph()

    for _, row in df.iterrows():
        judges = row.get("meta_judge")
        case_id = row.get("case_id")
        if not isinstance(judges, list) or pd.isna(case_id):
            continue

        case_node = f"case:{int(case_id)}"
        if not G.has_node(case_node):
            G.add_node(case_node, bipartite=1, case_id=int(case_id))

        for j in judges:
            if not G.has_node(j):
                G.add_node(j, bipartite=0)
            G.add_edge(j, case_node)

    return G


def build_statute_co_citation(ds: CourtDataset) -> nx.Graph:
    """Build a statute co-citation network.

    Nodes are statute names. Edge (A, B) means they are co-cited in the same document.
    """
    from court_il.entities import extract_statute_refs

    df = ds.df
    G = nx.Graph()
    col = "clean_text" if "clean_text" in df.columns else "text"

    for _, row in df.iterrows():
        text = row.get(col, "")
        if not isinstance(text, str) or not text:
            continue

        statutes = extract_statute_refs(text)
        statute_names = list({e.text for e in statutes})

        for name in statute_names:
            if not G.has_node(name):
                G.add_node(name)

        for s1, s2 in combinations(statute_names, 2):
            if G.has_edge(s1, s2):
                G[s1][s2]["weight"] += 1
            else:
                G.add_edge(s1, s2, weight=1)

    return G


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def to_gexf(G: nx.Graph, path: str | Path) -> None:
    """Export a NetworkX graph to GEXF format."""
    nx.write_gexf(G, str(path))


def to_graphml(G: nx.Graph, path: str | Path) -> None:
    """Export a NetworkX graph to GraphML format."""
    nx.write_graphml(G, str(path))
