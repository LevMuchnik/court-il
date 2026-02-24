"""Visualization utilities."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

if TYPE_CHECKING:
    from court_il.dataset import CourtDataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hebrew font setup
# ---------------------------------------------------------------------------

_HEBREW_FONTS = ["David", "Noto Sans Hebrew", "Arial", "DejaVu Sans"]


def setup_hebrew_fonts(font_name: str | None = None) -> None:
    """Configure matplotlib for Hebrew text rendering.

    Tries a list of common Hebrew-capable fonts and sets the first available one.
    """
    import matplotlib.font_manager as fm

    available = {f.name for f in fm.fontManager.ttflist}

    if font_name and font_name in available:
        plt.rcParams["font.family"] = font_name
        return

    for font in _HEBREW_FONTS:
        if font in available:
            plt.rcParams["font.family"] = font
            logger.info("Using Hebrew font: %s", font)
            return

    logger.warning(
        "No Hebrew font found. Install David, Noto Sans Hebrew, or Arial "
        "for proper Hebrew rendering."
    )


def _apply_style() -> None:
    """Apply publication-ready defaults."""
    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "figure.dpi": 100,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------


def plot_cases_over_time(
    ds: CourtDataset,
    *,
    by: str | None = None,
    freq: str = "Y",
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure:
    """Plot number of cases filed per time period.

    Args:
        ds: CourtDataset instance.
        by: Column to group by (e.g., "Type" for stacked bars).
        freq: Frequency string ('Y', 'Q', 'M').
        ax: Optional axes for embedding in custom layouts.
    """
    _apply_style()
    df = ds.df.copy()

    if "VerdictDt" not in df.columns:
        raise ValueError("Dataset must have a VerdictDt column")

    df["_period"] = pd.to_datetime(df["VerdictDt"], errors="coerce").dt.to_period(freq)
    df = df.dropna(subset=["_period"])

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    if by and by in df.columns:
        pivot = df.groupby(["_period", by]).size().unstack(fill_value=0)
        pivot.index = pivot.index.astype(str)
        pivot.plot(kind="bar", stacked=True, ax=ax)
        ax.legend(title=by)
    else:
        counts = df.groupby("_period").size()
        counts.index = counts.index.astype(str)
        counts.plot(kind="bar", ax=ax)

    ax.set_xlabel("Period")
    ax.set_ylabel("Number of Documents")
    ax.set_title("Cases Over Time")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def plot_type_distribution(
    ds: CourtDataset,
    *,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure:
    """Bar chart of document type distribution."""
    _apply_style()
    df = ds.df

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    if "Type" in df.columns:
        counts = df["Type"].value_counts()
        counts.plot(kind="bar", ax=ax)
        ax.set_xlabel("Document Type")
        ax.set_ylabel("Count")
        ax.set_title("Document Type Distribution")
        ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    return fig


def plot_judge_activity(
    ds: CourtDataset,
    *,
    top_n: int = 20,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure:
    """Horizontal bar chart of top N most active judges."""
    _apply_style()
    df = ds.df

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    if "meta_judge" in df.columns:
        judges = df["meta_judge"].dropna()
        all_judges: list[str] = []
        for val in judges:
            if isinstance(val, list):
                all_judges.extend(val)
        if all_judges:
            judge_counts = pd.Series(all_judges).value_counts().head(top_n)
            judge_counts.iloc[::-1].plot(kind="barh", ax=ax)
            ax.set_xlabel("Number of Documents")
            ax.set_title(f"Top {top_n} Most Active Judges")

    fig.tight_layout()
    return fig


def plot_network_graph(
    G: nx.Graph,
    *,
    layout: str = "spring",
    node_color_by: str | None = None,
    max_nodes: int | None = None,
    min_degree: int | None = None,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure:
    """Visualize a NetworkX graph.

    Args:
        G: NetworkX graph.
        layout: Layout algorithm ('spring', 'kamada_kawai', 'circular').
        node_color_by: Node attribute to color by.
        max_nodes: Maximum nodes to display (highest degree).
        min_degree: Only show nodes with degree >= this.
        ax: Optional axes.
    """
    _apply_style()

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    # Filter graph
    H = G.copy()
    if min_degree is not None:
        nodes_to_keep = [n for n, d in H.degree() if d >= min_degree]
        H = H.subgraph(nodes_to_keep).copy()
    if max_nodes is not None and len(H) > max_nodes:
        top_nodes = sorted(H.degree(), key=lambda x: x[1], reverse=True)[:max_nodes]
        H = H.subgraph([n for n, _ in top_nodes]).copy()

    if len(H) == 0:
        ax.text(0.5, 0.5, "No nodes to display", ha="center", va="center")
        return fig

    # Layout
    layout_funcs = {
        "spring": nx.spring_layout,
        "kamada_kawai": nx.kamada_kawai_layout,
        "circular": nx.circular_layout,
    }
    layout_func = layout_funcs.get(layout, nx.spring_layout)
    pos = layout_func(H)

    # Node colors
    node_colors = None
    if node_color_by:
        vals = [H.nodes[n].get(node_color_by, 0) for n in H.nodes()]
        try:
            node_colors = [float(v) if v is not None else 0 for v in vals]
        except (ValueError, TypeError):
            node_colors = None

    nx.draw_networkx(
        H,
        pos,
        ax=ax,
        node_size=50,
        node_color=node_colors if node_colors else "steelblue",
        with_labels=False,
        edge_color="gray",
        alpha=0.7,
        width=0.5,
    )
    ax.set_title(f"Network ({len(H)} nodes, {H.number_of_edges()} edges)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_citation_heatmap(
    ds: CourtDataset,
    *,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure:
    """Citation heatmap: year of citing case vs year of cited case."""
    _apply_style()

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    df = ds.df
    if "cited_cases" not in df.columns or "Year" not in df.columns:
        ax.text(
            0.5, 0.5,
            "Run extract_all_citations() first",
            ha="center", va="center",
        )
        return fig

    # Build year-year matrix from citations
    # This is a simplified version — extract years from cited case numbers
    from court_il.entities import CASE_CITATION_RE

    year_pairs: list[tuple[int, int]] = []
    for _, row in df.iterrows():
        citing_year = row.get("Year")
        citations = row.get("cited_cases", [])
        if not isinstance(citations, list) or pd.isna(citing_year):
            continue
        for ent in citations:
            cite_text = ent.text if hasattr(ent, "text") else str(ent)
            m = CASE_CITATION_RE.search(cite_text)
            if m:
                cited_yr = int(m.group(3))
                if cited_yr < 100:
                    cited_yr += 1900 if cited_yr >= 30 else 2000
                year_pairs.append((int(citing_year), cited_yr))

    if not year_pairs:
        ax.text(0.5, 0.5, "No citation year pairs found", ha="center", va="center")
        return fig

    pair_df = pd.DataFrame(year_pairs, columns=["citing_year", "cited_year"])
    heatmap = pair_df.groupby(["citing_year", "cited_year"]).size().unstack(fill_value=0)
    ax.imshow(heatmap.values, aspect="auto", cmap="YlOrRd")
    ax.set_xlabel("Cited Year")
    ax.set_ylabel("Citing Year")
    ax.set_title("Citation Heatmap")
    fig.tight_layout()
    return fig


def plot_mador_breakdown(
    ds: CourtDataset,
    *,
    freq: str = "Y",
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure:
    """Stacked area chart of subject-matter breakdown over time."""
    _apply_style()
    df = ds.df.copy()

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()  # type: ignore[assignment]

    if "meta_mador_nm" not in df.columns or "VerdictDt" not in df.columns:
        ax.text(0.5, 0.5, "Missing required columns", ha="center", va="center")
        return fig

    df["_period"] = pd.to_datetime(df["VerdictDt"], errors="coerce").dt.to_period(freq)
    df = df.dropna(subset=["_period", "meta_mador_nm"])

    pivot = df.groupby(["_period", "meta_mador_nm"]).size().unstack(fill_value=0)
    pivot.index = pivot.index.astype(str)
    pivot.plot(kind="area", stacked=True, ax=ax, alpha=0.7)
    ax.set_xlabel("Period")
    ax.set_ylabel("Number of Documents")
    ax.set_title("Subject-Matter Breakdown Over Time")
    ax.legend(title="Mador", bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot accessor
# ---------------------------------------------------------------------------


class _PlotAccessor:
    """Accessor for plot methods on CourtDataset instances."""

    def __init__(self, ds: CourtDataset):
        self._ds = ds

    def cases_over_time(self, **kwargs) -> matplotlib.figure.Figure:
        return plot_cases_over_time(self._ds, **kwargs)

    def type_distribution(self, **kwargs) -> matplotlib.figure.Figure:
        return plot_type_distribution(self._ds, **kwargs)

    def judge_activity(self, **kwargs) -> matplotlib.figure.Figure:
        return plot_judge_activity(self._ds, **kwargs)

    def network(self, G: nx.Graph, **kwargs) -> matplotlib.figure.Figure:
        return plot_network_graph(G, **kwargs)

    def citation_heatmap(self, **kwargs) -> matplotlib.figure.Figure:
        return plot_citation_heatmap(self._ds, **kwargs)

    def mador_breakdown(self, **kwargs) -> matplotlib.figure.Figure:
        return plot_mador_breakdown(self._ds, **kwargs)
