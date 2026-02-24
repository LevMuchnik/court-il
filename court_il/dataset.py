"""CourtDataset class — data loading, caching, and core API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from court_il.filters import apply_filters, text_search
from court_il.parsing import html_to_text, normalize_dates, parse_all_meta_lists

_HF_REPO = "LevMuchnik/SupremeCourtOfIsrael"
_HF_FILENAME = "cases_all.parquet"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "court_il"


class CourtDataset:
    """Immutable wrapper around a pandas DataFrame of Israeli Supreme Court documents.

    Filters and transformations return new instances; the original is never mutated.
    Expensive operations (HTML cleaning) are lazy-computed on first access.
    """

    __slots__ = ("_df", "_clean_texts_cached")

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._clean_texts_cached = False

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
    ) -> CourtDataset:
        """Load the dataset from a local file or HuggingFace.

        Args:
            path: Path to a local parquet/CSV file. If None, downloads from HuggingFace.
            force_download: Force re-download even if cached.
            cache_dir: Directory for caching downloaded files.

        Returns:
            A new CourtDataset instance.
        """
        if path is not None:
            path = Path(path)
            if path.suffix == ".csv":
                df = pd.read_csv(path)
            else:
                df = pd.read_parquet(path)
        else:
            from huggingface_hub import hf_hub_download

            cache = Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR
            cache.mkdir(parents=True, exist_ok=True)
            local_path = hf_hub_download(
                repo_id=_HF_REPO,
                filename=_HF_FILENAME,
                repo_type="dataset",
                cache_dir=str(cache),
                force_download=force_download,
            )
            df = pd.read_parquet(local_path)

        return cls._from_dataframe(df)

    @classmethod
    def _from_dataframe(cls, df: pd.DataFrame) -> CourtDataset:
        """Create a CourtDataset from an existing DataFrame (parses lists + dates).

        Makes a copy of the input DataFrame to avoid mutating the caller's data.
        """
        df = cls._prepare_df(df.copy())
        return cls(df)

    @staticmethod
    def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
        """Apply list parsing and date normalization to a DataFrame."""
        parse_all_meta_lists(df)
        normalize_dates(df)
        return df

    @property
    def df(self) -> pd.DataFrame:
        """Read-only access to the underlying DataFrame."""
        return self._df

    def __len__(self) -> int:
        return len(self._df)

    def __repr__(self) -> str:
        n_cases = self._df["case_id"].nunique() if "case_id" in self._df.columns else "?"
        return f"CourtDataset({len(self._df)} documents, {n_cases} cases)"

    @property
    def clean_texts(self) -> pd.Series:
        """Lazy-computed clean text Series. Cached on first access."""
        if not self._clean_texts_cached:
            tqdm.pandas(desc="Cleaning HTML")
            self._df["clean_text"] = self._df["text"].progress_apply(
                lambda x: html_to_text(x) if isinstance(x, str) else ""
            )
            self._clean_texts_cached = True
        return self._df["clean_text"]

    def cases(self) -> pd.DataFrame:
        """Deduplicate to one row per case_id.

        Prefers פסק-דין over החלטה; when tied, picks the latest VerdictDt.
        """
        df = self._df.copy()

        # Assign priority: פסק-דין = 0 (preferred), else 1
        df["_type_priority"] = df["Type"].apply(lambda x: 0 if x == "פסק-דין" else 1)

        # Sort so preferred rows come first
        sort_cols = ["case_id", "_type_priority"]
        ascending = [True, True]
        if "VerdictDt" in df.columns:
            sort_cols.append("VerdictDt")
            ascending.append(False)  # latest date first

        df = df.sort_values(sort_cols, ascending=ascending)
        df = df.drop_duplicates(subset=["case_id"], keep="first")
        df = df.drop(columns=["_type_priority"])
        return df.reset_index(drop=True)

    def metadata_coverage(self) -> pd.DataFrame:
        """Report fill rate for each meta_* column."""
        meta_cols = [c for c in self._df.columns if c.startswith("meta_")]
        records = []
        for col in meta_cols:
            total = len(self._df)
            non_null = self._df[col].notna().sum()
            # For list columns, also count non-empty lists
            if self._df[col].dtype == object:
                non_empty = self._df[col].apply(
                    lambda x: x is not None and x != [] and x != ""
                ).sum()
            else:
                non_empty = non_null
            records.append(
                {
                    "column": col,
                    "total": total,
                    "non_null": int(non_null),
                    "non_empty": int(non_empty),
                    "fill_rate": round(non_empty / total, 4) if total > 0 else 0.0,
                }
            )
        return pd.DataFrame(records)

    def sample(self, n: int, *, seed: int) -> CourtDataset:
        """Return a random sample as a new CourtDataset.

        Args:
            n: Number of documents to sample.
            seed: Random seed (required for reproducibility).
        """
        sampled = self._df.sample(n=min(n, len(self._df)), random_state=seed)
        ds = CourtDataset(sampled.copy())
        ds._clean_texts_cached = self._clean_texts_cached
        return ds

    def filter(self, **kwargs: Any) -> CourtDataset:
        """Return a filtered CourtDataset. See filters.apply_filters for kwargs."""
        filtered = apply_filters(self._df, **kwargs)
        ds = CourtDataset(filtered)
        ds._clean_texts_cached = self._clean_texts_cached
        return ds

    def search(self, query: str, *, regex: bool = False) -> CourtDataset:
        """Search clean_text for a substring or regex pattern."""
        # Ensure clean_text is computed
        _ = self.clean_texts
        filtered = text_search(self._df, query, regex=regex)
        ds = CourtDataset(filtered)
        ds._clean_texts_cached = True
        return ds

    # ------------------------------------------------------------------
    # Convenience methods wired in later phases
    # ------------------------------------------------------------------

    def extract_all_citations(self) -> CourtDataset:
        """Extract case citations and statute references (regex-based)."""
        from court_il.entities import extract_citations_batch, extract_statute_refs_batch

        _ = self.clean_texts
        df = self._df.copy()
        df["cited_cases"] = extract_citations_batch(df)
        df["cited_statutes"] = extract_statute_refs_batch(df)
        ds = CourtDataset(df)
        ds._clean_texts_cached = True
        return ds

    def to_citation_network(self, **kwargs):
        """Build a citation network. See network.build_citation_network."""
        from court_il.network import build_citation_network

        return build_citation_network(self, **kwargs)

    def to_judge_network(self):
        """Build a judge co-occurrence network. See network.build_judge_cooccurrence."""
        from court_il.network import build_judge_cooccurrence

        return build_judge_cooccurrence(self)

    def to_judge_panel(self, **kwargs):
        """Build a judge-time panel. See panel.build_judge_panel."""
        from court_il.panel import build_judge_panel

        return build_judge_panel(self, **kwargs)

    def to_court_panel(self, **kwargs):
        """Build a court-time panel. See panel.build_court_panel."""
        from court_il.panel import build_court_panel

        return build_court_panel(self, **kwargs)

    def to_subject_panel(self, **kwargs):
        """Build a subject-time panel. See panel.build_subject_panel."""
        from court_il.panel import build_subject_panel

        return build_subject_panel(self, **kwargs)

    def extract_all_entities_llm(self, **kwargs) -> CourtDataset:
        """Run LLM-based NER on all documents. See entities.extract_entities_llm_batch."""
        from court_il.entities import extract_entities_llm_batch

        _ = self.clean_texts
        df = self._df.copy()
        df["entities_llm"] = extract_entities_llm_batch(self, **kwargs)
        ds = CourtDataset(df)
        ds._clean_texts_cached = True
        return ds

    def extract_all_entities(self) -> CourtDataset:
        """Run regex + LLM NER and merge results."""
        from court_il.entities import (
            extract_citations_batch,
            extract_entities_llm_batch,
            extract_statute_refs_batch,
            merge_entities,
        )

        _ = self.clean_texts
        df = self._df.copy()
        df["cited_cases"] = extract_citations_batch(df)
        df["cited_statutes"] = extract_statute_refs_batch(df)
        df["entities_llm"] = extract_entities_llm_batch(self)

        def _merge_row(row):
            regex_ents = list(row.get("cited_cases", []) or []) + list(
                row.get("cited_statutes", []) or []
            )
            llm_ents = list(row.get("entities_llm", []) or [])
            return merge_entities(regex_ents, llm_ents)

        df["entities"] = df.apply(_merge_row, axis=1)
        ds = CourtDataset(df)
        ds._clean_texts_cached = True
        return ds

    def add_embeddings(self, model_name: str | None = None, **kwargs) -> CourtDataset:
        """Add document embeddings. See nlp.LegalEmbedder."""
        from court_il.nlp import LegalEmbedder

        embedder = LegalEmbedder(model_name=model_name) if model_name else LegalEmbedder()
        _ = self.clean_texts
        df = self._df.copy()
        embeddings = embedder.embed_batch(df["clean_text"].tolist(), **kwargs)
        df["embedding"] = list(embeddings)
        ds = CourtDataset(df)
        ds._clean_texts_cached = True
        return ds

    @property
    def plot(self):
        """Access plot methods via accessor pattern."""
        from court_il.viz import _PlotAccessor

        return _PlotAccessor(self)
