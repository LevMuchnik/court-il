# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`court-il` is a Python library providing researcher-friendly access to ~750,000 Israeli Supreme Court documents hosted on HuggingFace (`LevMuchnik/SupremeCourtOfIsrael`). The dataset is a single Parquet file (`cases_all.parquet`) with 44 columns of case text (raw HTML), metadata, and provenance fields.

**Status:** Pre-implementation. The full specification lives in `docs/SPEC.md`. No source code, `pyproject.toml`, or tests exist yet.

## Build & Development Commands

```bash
# Environment setup (uv is the package manager)
uv sync --all-extras        # Install all dependencies including dev
uv sync                     # Core only

# Running tests
uv run pytest               # All tests
uv run pytest tests/test_parsing.py           # Single file
uv run pytest tests/test_parsing.py::test_fn  # Single test

# Linting & type checking
uv run ruff check .
uv run mypy court_il/

# Run scripts/notebooks
uv run python examples/quick_start.py
uv run jupyter lab
```

## Architecture

The central abstraction is `CourtDataset` — an immutable wrapper around a pandas DataFrame. Filters and transformations return new instances; the original is never mutated. Expensive operations (HTML cleaning, embeddings) are lazy-computed on first access.

### Module layout (`court_il/`)

| Module | Purpose |
|---|---|
| `dataset.py` | `CourtDataset` class — loading, caching, sampling. Main entry point. |
| `parsing.py` | HTML-to-text (BeautifulSoup, `html.parser` backend), `ast.literal_eval()` for list-as-string meta columns |
| `filters.py` | Chainable `.filter()` / `.search()` returning new `CourtDataset` instances |
| `entities.py` | Regex extraction (citations, statutes, money) + LLM-based NER via LiteLLM |
| `network.py` | NetworkX graph builders — citations, judge co-occurrence, lawyer networks, statute co-citation |
| `panel.py` | Panel data construction (judge-year, court-quarter, subject-year) for econometric analysis |
| `stats.py` | Statistical helpers — fixed effects, DiD, trend tests. Wraps statsmodels/linearmodels |
| `nlp.py` | HuggingFace/Legal-HeBERT integration — embeddings, NER, classification with 512-token chunking |
| `viz.py` | Matplotlib plots with Hebrew font support |

### Implementation phases (from spec)

1. **Core:** `dataset`, `parsing`, `filters`, `utils`
2. **Entities & Networks:** `entities` (regex), `network`, `panel`
3. **LLM NER:** `entities` (LLM via LiteLLM)
4. **Stats & NLP:** `stats`, `nlp`
5. **Visualization:** `viz`
6. **Polish:** README, docs, examples, PyPI, CI/CD

## Key Design Principles

- **Immutable operations** — filters/transforms return new `CourtDataset`, never mutate
- **Lazy computation** — expensive ops cached on first access
- **Pandas-native** — `CourtDataset.df` is always a standard DataFrame
- **Graceful degradation** — optional deps (`[nlp]`, `[stats]`, `[ner]`) raise `ImportError` only on use, not on import
- **Reproducibility** — all random ops (sampling) require explicit `seed`

## Dataset Pitfalls

These are critical for correct implementation:

- **List-as-string columns:** `meta_judge`, `meta_side_nm`, `meta_side_ty`, `meta_lawyer_nm`, `meta_judge_nm_first`, `meta_judge_nm_last` store Python lists as strings (`"['name1', 'name2']"`). Must parse with `ast.literal_eval()` with error handling.
- **Metadata sparsity:** `meta_*` fields are only ~35% populated.
- **HTML in `text`:** Contains Word-generated markup (`mso-` CSS, `<font>` tags). Use BeautifulSoup `get_text()` as baseline.
- **Case number normalization:** Format is `TYPE NUMBER/YY` (e.g., `בג"ץ 1234/05`). Variations exist in spacing and quote characters (`"` vs `״`).
- **Multiple docs per case:** `case_id` groups multiple documents (judgments, decisions, orders).
- **Text size range:** 1KB to 160KB per document — embedder must handle via chunking.

## Optional Dependency Groups

```toml
nlp = ["transformers>=4.30", "torch>=2.0"]
stats = ["scipy>=1.10", "statsmodels>=0.14", "linearmodels>=5.0"]
ner = ["litellm>=1.40"]
all = ["court-il[nlp,stats,ner]"]
dev = ["pytest>=7.0", "pytest-cov", "ruff", "mypy", "jupyter"]
```

## Test Data

- `docs/sample_cases_all.csv` — 100-row sample for unit tests
- `docs/cases_all.parquet` — full dataset for integration tests

## Reference Docs

- `docs/SPEC.md` — complete specification (930 lines) with all module APIs, regex patterns, and design decisions
- `docs/NER_ENTITIES.md` — 10 entity type definitions with examples
- `docs/NER_LLM_PROMPT.md` — system prompt template for LLM-based NER
