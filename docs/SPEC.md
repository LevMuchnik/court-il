# `court-il` — Python Library Specification

**Israel Supreme Court Data Toolkit for Researchers and Developers**

Version 0.1 — February 2026

---

## 1  Purpose and Scope

`court-il` is a Python library that provides ergonomic, researcher-friendly access to the Israeli Supreme Court dataset assembled by the project *"Building and Accessibility of a Legal Database and Development of a Language Model for the Legal Domain"* (Hebrew University / Israel Innovation Authority, Track 5c).

The dataset, hosted on HuggingFace (`LevMuchnik/SupremeCourtOfIsrael`), contains approximately 750,000 court documents spanning decades of Israeli Supreme Court rulings. Each record pairs the full document text (in raw HTML) with rich metadata — case identifiers, judges, lawyers, parties, dates, document types, subject classifications, and more.

The library's goals, as defined in the project proposal, are to:

1. **Lower the barrier to entry** for working with the dataset.
2. **Provide bulk data retrieval** from the HuggingFace-hosted Parquet file.
3. **Enable integration with language models** — specifically Legal-HeBERT and other HuggingFace transformer models trained on Hebrew legal text.
4. **Construct analytical data structures** — panels over time, geographic cross-sections, subject-based slices — that support statistical and econometric analysis.
5. **Expose link structures as networks** — citations between rulings, references to statutes, shared judges/lawyers — for graph-based research.
6. **Support visualization** for policy-oriented exploration.

### 1.1  What the Library Is Not

- It is **not** a web scraper or crawler. It consumes data already collected and published.
- It is **not** a full NLP pipeline. It provides *hooks* into HuggingFace models, not its own training or fine-tuning infrastructure.
- It is **not** a database engine. It loads data into pandas DataFrames and lets users leverage the pandas/numpy/networkx ecosystem.

---

## 2  Background: The Dataset

### 2.1  Source and Format

| Property | Value |
|---|---|
| HuggingFace repo | `LevMuchnik/SupremeCourtOfIsrael` |
| File | `cases_all.parquet` |
| Format | Apache Parquet (columnar) |
| Approximate rows | ~750,000 court documents |
| Language | Hebrew (with occasional Aramaic, Latin legal terms) |

### 2.2  Column Schema

The dataset has 44 columns. They fall into three groups:

#### Core Document Fields

| Column | Type | Description |
|---|---|---|
| `case_id` | int | Unique identifier for the *case* (multiple documents may share a case_id) |
| `Id` | int | Unique identifier for the *document* within the system |
| `CaseNum` | int | The numeric portion of the case number |
| `CaseDesc` | str | Full case designation, e.g. `עע"מ 8284/08` |
| `CaseName` | str | Case title (plaintiff vs. defendant), e.g. `תעשיות אבן וסיד בע"מ נ. מינהל מקרקעי ישראל` |
| `Year` | int | Year the case was filed |
| `Type` | str | Document type: `פסק-דין` (judgment) or `החלטה` (decision/order) |
| `TypeCode` | int | Numeric code for document type |
| `Technical` | bool | Whether the document is classified as "technical" |
| `Pages` | int | Number of pages |
| `VerdictDt` | datetime | Date of the verdict/decision |
| `CreatedDate` | datetime | Date the document was entered into the system |
| `text` | str | **Full document body** — raw HTML as scraped from Nevo/court systems |
| `html_title` | str | The HTML `<title>` tag content |
| `document_hash` | str | SHA-256 hash for deduplication |

#### File-System Provenance Fields

| Column | Type | Description |
|---|---|---|
| `file_name` | str | Original file path in the scraped archive |
| `Path` | str | Directory path in the archive |
| `FileName` | str | File name in the archive |
| `DocName` | str | Original document name (`.doc` extension) |
| `CodeVolume` | int | Volume code |
| `download_time` | datetime | When the document was downloaded |
| `number_of_case_documents` | int | Total documents in this case |

#### Metadata Fields (prefix `meta_`)

These fields are extracted from the court system's structured metadata. Not all records have them populated (~35% coverage in typical samples; varies by era).

| Column | Type | Description | Example |
|---|---|---|---|
| `meta_case_nm` | str | Case name (from metadata) | `גבריאל לוי נ. מדינת ישראל` |
| `meta_case_nbr` | str | Case number (from metadata) | `ע"פ 4682/01` |
| `meta_case_dt` | date | Case filing date | `2001-06-13` |
| `meta_verdict_dt` | date | Verdict date | `2001-11-06` |
| `meta_verdict_ty` | str | Verdict type | `החלטה` |
| `meta_verdict_nbr` | float | Verdict number within the case | `4.0` |
| `meta_verdict_pages` | float | Number of pages | `2.0` |
| `meta_verdict_file_nm` | str | Verdict file identifier | `01046820.G04` |
| `meta_judge` | str (list repr) | Judge name(s) | `['מישאל חשין']` |
| `meta_judge_nm_first` | str (list repr) | Judge first name(s) | `['מישאל']` |
| `meta_judge_nm_last` | str (list repr) | Judge last name(s) | `['חשין']` |
| `meta_side_nm` | str (list repr) | Names of parties | `['גבריאל לוי', 'משה עטייה', 'מדינת ישראל']` |
| `meta_side_ty` | str (list repr) | Party roles | `['תביעה', 'תביעה', 'הגנה']` |
| `meta_lawyer_nm` | str (list repr) | Lawyer name(s) | `['ניר שמחה', 'פרקליטות המדינה']` |
| `meta_mador_nm` | str | Legal division/department | `פלילי` |
| `meta_inyan_nm` | str | Subject/matter classification | `ע"פ` |
| `meta_court_nm` | str | Court name | `בית המשפט העליון` |
| `meta_sec_appeal` | float | Whether this is a secondary appeal | `0.0` |
| `meta_is_technical` | str | Technical classification (from meta) | `false` |
| `meta_ProgId` | str | Source program identifier | `Word.Document` |

**Important implementation note:** The `meta_judge`, `meta_side_nm`, `meta_side_ty`, `meta_lawyer_nm`, `meta_judge_nm_first`, and `meta_judge_nm_last` columns store Python list representations as strings (e.g., `"['חשין']"`). The library must parse these into actual Python lists.

---

## 3  Architecture Overview

```
court-il/
├── court_il/
│   ├── __init__.py          # Public API re-exports
│   ├── dataset.py           # Data loading and caching (CourtDataset class)
│   ├── parsing.py           # HTML-to-text extraction, metadata list parsing
│   ├── filters.py           # Chainable query/filter helpers
│   ├── entities.py          # Entity extraction: regex + LLM-based NER via LiteLLM
│   ├── network.py           # Citation and co-occurrence network construction
│   ├── panel.py             # Time-series and panel data construction
│   ├── stats.py             # Statistical and econometric helpers
│   ├── nlp.py               # HuggingFace / Legal-HeBERT integration
│   ├── viz.py               # Visualization utilities
│   └── utils.py             # Shared helpers (date parsing, Hebrew normalization)
├── tests/
├── examples/                # Jupyter notebooks demonstrating usage
├── .env.example             # Template for LLM and other environment variables
├── pyproject.toml           # Project metadata and dependencies (managed by uv)
├── uv.lock                  # Locked dependency versions (generated by uv)
└── README.md                # Project overview, installation, quick-start guide
```

### 3.1  Environment and Package Management

The project uses **[uv](https://docs.astral.sh/uv/)** as its package and environment manager. `uv` replaces `pip`, `pip-tools`, `venv`, and `poetry` with a single, fast tool written in Rust.

#### Development setup

```bash
# Clone and enter the project
git clone https://github.com/<org>/court-il.git
cd court-il

# Create a virtual environment and install all dependencies (including dev)
uv sync --all-extras

# Or install only core dependencies
uv sync

# Run tests
uv run pytest

# Run a script or notebook
uv run python examples/quick_start.py
uv run jupyter lab
```

#### End-user installation

```bash
# Install from PyPI (once published)
uv pip install court-il
uv pip install court-il[nlp]         # adds transformers, torch
uv pip install court-il[stats]       # adds scipy, statsmodels, linearmodels
uv pip install court-il[ner]         # adds litellm for LLM-based NER
uv pip install court-il[all]         # everything

# Or with standard pip (uv is not required for end users)
pip install court-il[all]
```

#### `pyproject.toml` structure

The `pyproject.toml` must define the following extras groups:

```toml
[project.optional-dependencies]
nlp = ["transformers>=4.30", "torch>=2.0"]
stats = ["scipy>=1.10", "statsmodels>=0.14", "linearmodels>=5.0"]
ner = ["litellm>=1.40"]
all = ["court-il[nlp,stats,ner]"]
dev = ["pytest>=7.0", "pytest-cov", "ruff", "mypy", "jupyter"]
```

### 3.2  README.md

The repository must include a `README.md` with the following sections:

1. **Project title and badges** — PyPI version, Python version support (>=3.10), license badge.
2. **One-paragraph description** — What the library does, who it's for, link to the HuggingFace dataset.
3. **Installation** — `uv pip install court-il` and extras, plus a note that `uv` is recommended but `pip` also works.
4. **Quick start** — A 10-line code example that loads the dataset, filters, and produces a simple output (e.g., count by year).
5. **Features overview** — Brief descriptions of each module with links to example notebooks.
6. **NER configuration** — How to set up `.env` with LLM credentials for entity extraction (see Section 4.4).
7. **Dataset description** — Summary of columns, size (~750K documents), link to HuggingFace.
8. **Citation** — BibTeX entry for academic use.
9. **License** — (to be determined by project).
10. **Contributing** — How to set up the dev environment with `uv sync --all-extras`.

### 3.3  Dependencies

| Package | Purpose | Required? |
|---|---|---|
| `pandas` >= 1.5 | Core data structure | Yes |
| `pyarrow` | Parquet reading | Yes |
| `huggingface_hub` | Dataset download | Yes |
| `beautifulsoup4` | HTML parsing | Yes |
| `networkx` | Graph/network construction | Yes |
| `matplotlib` | Visualization | Yes |
| `numpy` | Numerical operations | Yes |
| `litellm` | LLM-based NER via any provider | Optional (for `entities` NER) |
| `transformers` | HuggingFace model inference | Optional (for `nlp` module) |
| `torch` | Model backend | Optional (for `nlp` module) |
| `scipy` | Statistical tests | Optional |
| `statsmodels` | Econometric models | Optional |
| `linearmodels` | Panel regressions (fixed effects) | Optional |
| `seaborn` | Enhanced visualization | Optional |

---

## 4  Module Specifications

### 4.1  `dataset` — Data Loading and Caching

This is the main entry point. The central class is `CourtDataset`.

```python
from court_il import CourtDataset

# Load from HuggingFace (downloads and caches on first call)
ds = CourtDataset.load()

# Load from a local file
ds = CourtDataset.load("path/to/cases_all.parquet")

# Access the underlying DataFrame
df = ds.df                    # pandas DataFrame with all columns
len(ds)                       # number of documents
ds.cases()                    # DataFrame grouped/deduplicated by case_id
```

#### Key behaviors:

- **Automatic download & caching:** On first call to `CourtDataset.load()` without arguments, the library downloads `cases_all.parquet` from `hf://datasets/LevMuchnik/SupremeCourtOfIsrael/cases_all.parquet` using `huggingface_hub.hf_hub_download()`. The file is cached in `~/.cache/court_il/`. Subsequent calls use the cache. A `force_download=True` parameter forces re-download.
- **List-column parsing:** On load, all `meta_*` columns that contain string representations of lists (see Section 2.2) are automatically parsed into proper Python lists using `ast.literal_eval`, with error handling for malformed entries (return `None`).
- **Date normalization:** `VerdictDt`, `CreatedDate`, `meta_verdict_dt`, and `meta_case_dt` are converted to `pandas.Timestamp`.
- **Clean text generation:** A new column `clean_text` is lazily computed (on first access) by running the HTML parser from `parsing.py` on the `text` column. This avoids the cost at load time.

```python
# Lazy clean text
texts = ds.clean_texts         # Series of cleaned Hebrew text (computed once, cached)
```

#### Sampling and subsetting:

```python
ds_sample = ds.sample(n=1000, seed=42)
ds_criminal = ds.filter(mador="פלילי")
ds_2010s = ds.filter(year_range=(2010, 2019))
```

### 4.2  `parsing` — HTML-to-Text and Metadata Parsing

The `text` column contains raw HTML scraped from court document systems. The HTML includes Word-generated markup (`mso-` styles), font definitions, and non-semantic formatting. The parser must:

1. Strip all HTML tags and CSS/style blocks.
2. Preserve paragraph structure (convert `<p>`, `<br>` to newlines).
3. Handle Hebrew RTL text correctly (no special action needed beyond stripping tags — the text itself is in logical order).
4. Remove boilerplate headers/footers if identifiable (e.g., repeated site banners).
5. Normalize whitespace (collapse multiple blank lines, trim).

```python
from court_il.parsing import html_to_text, parse_meta_list

clean = html_to_text(raw_html_string)     # str → str
names = parse_meta_list("['חשין', 'ברק']")  # str → ['חשין', 'ברק']
```

#### Implementation guidance:

- Use `BeautifulSoup` with the `html.parser` backend (no lxml dependency needed).
- For list parsing, use `ast.literal_eval()` wrapped in try/except. Some values may be plain strings (not lists) — detect and wrap in a single-element list.
- Provide a `parse_all_meta_lists(df)` function that processes all relevant columns in-place on the DataFrame.

### 4.3  `filters` — Querying and Subsetting

Provides a fluent, chainable API for common query patterns. All filters return new `CourtDataset` instances (immutable pattern).

```python
# By document type
ds.filter(doc_type="פסק-דין")              # judgments only
ds.filter(doc_type="החלטה")                # decisions/orders only

# By time
ds.filter(year=2015)                        # single year
ds.filter(year_range=(2000, 2010))          # inclusive range
ds.filter(verdict_after="2020-01-01")       # date threshold

# By participants
ds.filter(judge="ברק")                     # cases where judge name contains "ברק"
ds.filter(lawyer="פרקליטות המדינה")         # cases with State Attorney
ds.filter(party="מדינת ישראל")             # cases involving the state

# By subject/division
ds.filter(mador="פלילי")                   # criminal division
ds.filter(inyan="ע\"פ")                     # criminal appeals

# By text content (keyword search in clean_text)
ds.search("זכויות אדם")                    # full-text keyword search

# Chaining
result = (ds
    .filter(year_range=(2010, 2020))
    .filter(mador="פלילי")
    .filter(judge="חיות"))
```

#### Implementation guidance:

- Participant filters (judge, lawyer, party) must search inside the parsed lists, not do simple string matching on raw columns. Use `Series.apply()` with a membership test.
- The `search()` method should use simple substring matching on `clean_text`. No need for a full-text search engine. Consider accepting regex patterns.

### 4.4  `entities` — Entity Extraction (Regex + LLM-Based NER)

Extracts structured entities from the clean text of court documents. The module provides two complementary extraction strategies:

1. **Regex-based extraction** — fast, deterministic, no external dependencies. Best for well-structured patterns like case citations and statute references.
2. **LLM-based NER** — comprehensive, handles ambiguous entities (persons, organizations, legal terms, roles). Uses any LLM provider via **LiteLLM**. Requires the `[ner]` extra.

#### 4.4.1  Entity Types

The library recognizes 10 entity types (see `NER_ENTITIES.md` for full definitions):

| Code | Label | Extraction Method |
|---|---|---|
| `PERSON` | Person (judges, lawyers, parties) | LLM |
| `ORG` | Organization / government body | LLM |
| `COURT` | Court name / tribunal | LLM |
| `LAW_REF` | Law / statute reference | Regex + LLM |
| `CASE_REF` | Case citation (e.g., בג"ץ 1234/05) | Regex + LLM |
| `MONEY` | Monetary amount | Regex + LLM |
| `DATE` | Date / time period | LLM |
| `LOCATION` | Geographic location / address | LLM |
| `LEGAL_TERM` | Domain-specific legal terminology | LLM |
| `ROLE` | Legal role (שופט, תובע, etc.) | LLM |

Each extracted entity is represented as a dataclass:

```python
@dataclass
class Entity:
    entity_type: str          # One of the 10 codes above
    text: str                 # Text as it appears in the document
    start_offset: int | None  # Character offset from start of document
    end_offset: int | None    # Character offset (exclusive)
    confidence: float | None  # Model confidence (0–1), if available
    metadata: dict | None     # Entity-specific attributes (see below)
```

Optional metadata attributes per type: `normalized_name` (PERSON, ORG), `role` (PERSON), `currency`/`amount` (MONEY), `law_name`/`section` (LAW_REF).

#### 4.4.2  Regex-Based Extraction

Fast, offline extraction for structured patterns. No API calls needed.

```python
from court_il.entities import extract_citations, extract_statute_refs, extract_money

# Extract case citations
citations = extract_citations(clean_text)
# Returns: [Entity(entity_type="CASE_REF", text="ע"פ 1234/05", ...)]

# Extract statute/law references
statutes = extract_statute_refs(clean_text)
# Returns: [Entity(entity_type="LAW_REF", text="סעיף 34 לחוק החוזים", ...)]

# Extract monetary amounts
amounts = extract_money(clean_text)
# Returns: [Entity(entity_type="MONEY", text="500,000 ₪", metadata={"currency": "ILS", "amount": 500000})]

# Batch regex extraction over the entire dataset
ds_with_citations = ds.extract_all_citations()
# Adds columns: 'cited_cases', 'cited_statutes'
```

**Regex patterns** — Israeli legal citations follow well-known patterns:

- **Case citations:** `בג"ץ 1234/05`, `ע"א 5678/99`, `רע"א 3456/07`, etc. Pattern: abbreviation (2–6 Hebrew letters with optional `"`), space, number, `/`, year.
  - Regex: `([\u05D0-\u05EA"״]{2,6})\s+(\d{1,5})\s*/\s*(\d{2,4})`
- **Statute references:** `חוק <name>`, `פקודת <name>`, optionally followed by `סעיף <number>`.
- **Money:** Digits with optional commas, followed by `₪`, `שקלים`, `דולר`, `$`, etc.

#### 4.4.3  LLM-Based NER (via LiteLLM)

Full named entity recognition using an LLM. Extracts all 10 entity types, including those that are difficult to capture with regex (persons, organizations, legal terms, roles). Requires the `[ner]` extra (`litellm`).

**Configuration** is via environment variables (or a `.env` file):

```dotenv
# LLM (via LiteLLM) — required for NER analysis
LLM_MODEL=claude-sonnet-4-20250514
LLM_API_KEY=sk-...

# LLM optional parameters — omit or leave empty to use provider defaults
# LLM_API_BASE=                  # Custom API base URL (e.g. for Azure, local models)
# LLM_MAX_TOKENS=4096            # Max output tokens
# LLM_TEMPERATURE=0.0            # Sampling temperature
# LLM_MAX_INPUT_TOKENS=8000      # Max document chars sent to LLM (truncation threshold)
# LLM_TOP_P=                     # Nucleus sampling
# LLM_TIMEOUT=                   # Request timeout in seconds
```

The `.env.example` file in the repository root documents all variables.

**Usage:**

```python
from court_il.entities import extract_entities_llm, extract_entities_llm_batch

# Single document NER
entities = extract_entities_llm(clean_text)
# Returns: [Entity(entity_type="PERSON", text="חנן מלצר", start_offset=142, end_offset=151), ...]

# Batch NER over a filtered dataset (with rate limiting and progress bar)
ds_with_ner = ds.extract_all_entities_llm(max_concurrent=5)
# Adds column: 'entities' (list of Entity objects per document)

# Combine regex + LLM results (deduplicated)
ds_full = ds.extract_all_entities()  # runs regex first, then LLM, merges results
```

**System prompt** — The LLM is called with the following system prompt:

```
You are a legal NER system for Israeli court documents in Hebrew.
Extract the following entity types from the text:
- PERSON: names of people (judges, lawyers, parties, witnesses)
- ORG: organizations, companies, government bodies
- COURT: court names and tribunals
- LAW_REF: references to laws, regulations, statutes
- CASE_REF: citations to other court cases (e.g., בג"ץ 1234/05)
- MONEY: monetary amounts
- DATE: dates and time periods
- LOCATION: addresses and places
- LEGAL_TERM: domain-specific legal terms
- ROLE: legal roles (שופט, תובע, נתבע, עד, etc.)

Return a JSON array of objects with: entity_type, text, start_offset, end_offset.
Do NOT translate. Keep all text in the original language.
Return ONLY valid JSON, no other text.
```

The document's clean text is sent as the user message, truncated to `LLM_MAX_INPUT_TOKENS` characters if configured.

#### 4.4.4  Implementation Guidance

**LiteLLM integration:**

- Use `litellm.completion()` for the LLM call. LiteLLM provides a unified interface to OpenAI, Anthropic, Azure, Bedrock, local models, and others — the user just sets `LLM_MODEL` and `LLM_API_KEY`.
- Read configuration from environment variables at call time (not at import time) so that users can change settings between calls.
- Provide a `configure_llm()` function for programmatic configuration as an alternative to environment variables:

```python
from court_il.entities import configure_llm
configure_llm(model="claude-sonnet-4-20250514", api_key="sk-...", temperature=0.0)
```

**Response parsing:**

1. Strip markdown code block wrappers (`` ```json ... ``` ``) if present in the LLM response.
2. Parse as JSON array; non-array responses are treated as errors (return empty list, log warning).
3. Each object must have `entity_type` and `text` fields to be accepted.
4. Extra fields beyond the core four are stored in `Entity.metadata`.

**Caching and cost management:**

- LLM NER is expensive (~750K documents × LLM call). Results should be cacheable.
- Provide a `cache_dir` parameter (default: `~/.cache/court_il/ner/`). Cache keyed by `document_hash` + `LLM_MODEL`.
- Provide `ds.extract_all_entities_llm(skip_cached=True)` to resume interrupted batch runs.
- Log estimated cost per batch (based on token counts) before starting.

**Merging regex and LLM results:**

- When both methods extract the same entity (same text span), prefer the LLM result (richer metadata).
- Use character offset overlap (>50%) as the deduplication criterion.
- The merged output should indicate the `source` ("regex" or "llm") on each entity.

**Long document handling:**

- Documents exceeding `LLM_MAX_INPUT_TOKENS` should be truncated. Log a warning when truncation occurs.
- For very long documents, consider splitting into sections and making multiple LLM calls, then merging entities with adjusted offsets. This is an optional enhancement.

### 4.5  `network` — Citation and Co-Occurrence Networks

Constructs `networkx` graphs from the dataset. This is a key deliverable of the project — making links between cases, judges, lawyers, and statutes available as network structures.

```python
from court_il.network import build_citation_network, build_judge_cooccurrence

# Case citation network
# Nodes: case_id values. Edge (A → B) means case A cites case B.
G_citations = build_citation_network(ds)
# G_citations is a networkx.DiGraph
# Node attributes: year, case_desc, doc_type, mador
# Edge attributes: citing_text (the sentence containing the citation)

# Judge co-occurrence network
# Nodes: judge names. Edge (A, B) means A and B served on the same panel.
G_judges = build_judge_cooccurrence(ds)
# Edge attributes: weight (number of shared cases), case_ids

# Lawyer co-occurrence (opposing sides)
G_lawyers = build_lawyer_network(ds)

# Bipartite judge-case network
G_bipartite = build_judge_case_network(ds)

# Statute citation network
# Nodes: statute names. Edge (A, B) means they are co-cited in the same ruling.
G_statutes = build_statute_co_citation(ds)
```

#### Implementation guidance:

- `build_citation_network` depends on `entities.extract_citations`. It needs to match extracted case numbers back to `case_id` values in the dataset (via `CaseDesc` or `meta_case_nbr` matching). Not all cited cases will be in the dataset — external nodes should be marked with an attribute `in_dataset=False`.
- For judge co-occurrence, a panel is defined by all judges listed in `meta_judge` for a single document. Create edges between all pairs in the panel.
- All `build_*` functions should accept an optional pre-filtered `CourtDataset` so users can build networks for specific time periods or divisions.
- Provide `to_gexf()` and `to_graphml()` export helpers for use in external tools (Gephi, etc.).

### 4.6  `panel` — Panel and Time-Series Data Construction

Creates structured analytical datasets for statistical and econometric analysis. The goal is to generate data structures where rows are (entity × time) observations with computed features.

```python
from court_il.panel import build_judge_panel, build_court_panel, build_temporal_stats

# Judge-year panel: one row per (judge, year) with aggregated statistics
judge_panel = build_judge_panel(ds, freq="Y")
# Columns: judge_name, year, num_cases, num_judgments, num_decisions,
#           avg_pages, pct_criminal, pct_civil, unique_lawyers_faced, ...

# Court-level temporal statistics
court_stats = build_court_panel(ds, freq="Q")
# Columns: quarter, total_cases, avg_case_duration, type_distribution, ...

# Subject-matter panel
subject_panel = build_subject_panel(ds, freq="Y")
# Columns: mador, year, num_cases, avg_pages, top_judges, ...

# Custom aggregation
custom = ds.group_by(["Year", "meta_mador_nm"]).agg({
    "case_id": "nunique",
    "Pages": "mean",
})
```

#### Implementation guidance:

- The `freq` parameter should accept pandas frequency strings (`"Y"`, `"Q"`, `"M"`).
- Use `meta_verdict_dt` (or `VerdictDt`) as the time index.
- For judges who appear in lists, "explode" the judge column before grouping, so each judge gets their own row.
- Include a `case_duration` computed column where possible: `meta_verdict_dt - meta_case_dt`.
- Provide both wide-format (one column per feature) and long-format (tidy) outputs.

### 4.7  `stats` — Statistical and Econometric Helpers

Provides convenience wrappers for common statistical and econometric analyses on the panel data produced by the `panel` module. This module requires the `[stats]` extra (`scipy`, `statsmodels`).

The goal is **not** to replace `statsmodels` or `scipy`, but to pre-wire the most common analyses that legal researchers perform, reducing boilerplate.

```python
from court_il.stats import (
    summary_stats,
    trend_test,
    compare_groups,
    fixed_effects,
    difference_in_differences,
)

# Descriptive statistics with coverage reporting
summary = summary_stats(ds)
# Returns a DataFrame: column, count, missing%, mean/mode, std, min, max

# Mann-Kendall trend test on a time series
trend = trend_test(court_panel, value_col="total_cases", time_col="quarter")
# Returns: MannKendallResult(tau, p_value, trend_direction, slope)

# Compare two groups (e.g., criminal vs. civil case duration)
result = compare_groups(
    ds, group_col="meta_mador_nm",
    group_a="פלילי", group_b="אזרחי",
    value_col="case_duration"
)
# Returns: GroupComparison(mean_a, mean_b, t_stat, p_value, effect_size)

# Fixed-effects panel regression (wraps statsmodels PanelOLS)
fe_result = fixed_effects(
    panel=judge_panel,
    dependent="avg_pages",
    independent=["num_cases", "pct_criminal"],
    entity_col="judge_name",
    time_col="year"
)
# Returns: statsmodels results object with .summary()

# Difference-in-differences estimation
did_result = difference_in_differences(
    panel=judge_panel,
    dependent="num_cases",
    treat_col="is_treated",       # boolean column
    post_col="is_post_treatment", # boolean column
    controls=["pct_criminal"]
)
```

#### Implementation guidance:

- Each function should accept a pandas DataFrame (not only `CourtDataset`) so researchers can also use pre-processed data.
- `fixed_effects` should use `linearmodels.PanelOLS` if available, otherwise fall back to `statsmodels` OLS with entity dummies.
- All results should include both the statistical object and a plain-English summary string for quick inspection.
- Include a `to_latex()` method on result objects for paper-ready regression tables.

### 4.8  `nlp` — HuggingFace / Legal-HeBERT Integration

Provides a thin wrapper for applying HuggingFace transformer models — specifically Legal-HeBERT — to the court documents. This module requires the `[nlp]` extra.

**Context:** The project developed [Legal-HeBERT](https://github.com/avichaychriqui/Legal-HeBERT), a Hebrew legal BERT model. It is hosted on HuggingFace and can be used for embeddings, classification, NER, and masked language modeling.

```python
from court_il.nlp import LegalEmbedder, LegalNER, LegalClassifier

# Document embeddings using Legal-HeBERT
embedder = LegalEmbedder(model_name="avichai-test/Legal-HeBERT")
# Or use a custom model:
embedder = LegalEmbedder(model_name="your-org/your-model")

# Embed a single document
vec = embedder.embed(clean_text)             # numpy array, shape (768,)

# Batch embed (with automatic chunking for long documents)
vecs = embedder.embed_batch(ds.clean_texts)  # numpy array, shape (N, 768)

# Add embeddings as a column
ds_with_emb = ds.add_embeddings(embedder)    # adds 'embedding' column

# Named Entity Recognition
ner = LegalNER(model_name="avichai-test/Legal-HeBERT-NER")
entities = ner.extract(clean_text)
# Returns: [Entity(text="מדינת ישראל", label="ORG", start=45, end=57), ...]

# Classification (e.g., predict legal domain)
classifier = LegalClassifier(model_name="your-org/legal-topic-classifier")
label = classifier.predict(clean_text)
```

#### Implementation guidance:

- **Long document handling:** Court documents are often much longer than BERT's 512-token limit. The embedder should implement a chunking strategy: split the document into overlapping windows of 512 tokens, embed each window, and average (or max-pool) the resulting vectors. Document this behavior clearly.
- **Lazy model loading:** Models should be downloaded and loaded only when first used, not at import time. Use `transformers.AutoModel.from_pretrained()` and `AutoTokenizer.from_pretrained()`.
- **GPU/CPU handling:** Auto-detect CUDA availability. Default to CPU if no GPU. Allow explicit device selection.
- **The model name should be configurable.** Legal-HeBERT is the default, but users should be able to substitute any compatible HuggingFace model.
- **Batch processing** should include a progress bar (use `tqdm`) and support chunked processing to manage memory.

### 4.9  `viz` — Visualization

Provides ready-made visualizations for common exploratory tasks. All functions return `matplotlib` Figure objects that users can further customize.

```python
from court_il.viz import (
    plot_cases_over_time,
    plot_type_distribution,
    plot_judge_activity,
    plot_network_graph,
    plot_citation_heatmap,
    plot_mador_breakdown,
)

# Cases filed per year, stacked by document type
fig = plot_cases_over_time(ds, by="Type", freq="Y")

# Distribution of case types (bar chart)
fig = plot_type_distribution(ds)

# Top N most active judges over time
fig = plot_judge_activity(ds, top_n=20)

# Network visualization (using networkx + matplotlib)
fig = plot_network_graph(G_citations, layout="spring", node_color_by="year")

# Citation heatmap: year of citing case × year of cited case
fig = plot_citation_heatmap(ds)

# Subject-matter breakdown over time (stacked area)
fig = plot_mador_breakdown(ds, freq="Y")
```

#### Implementation guidance:

- Default to a clean, publication-ready style. Consider setting a custom `matplotlib` style on import (e.g., `seaborn-v0_8-whitegrid` or a custom rcParams dict).
- Hebrew text in labels and titles must render correctly. Document that users may need to install Hebrew fonts (e.g., David, Noto Sans Hebrew) and provide a helper function `viz.setup_hebrew_fonts()`.
- Network visualizations for large graphs should support sampling or filtering (e.g., show only nodes with degree > N).
- All plot functions should accept an `ax` parameter for embedding in user-defined figure layouts.

---

## 5  Public API Summary

The library should expose a concise top-level API:

```python
import court_il

# Loading
ds = court_il.load()                    # alias for CourtDataset.load()
ds = court_il.load("local_file.parquet")

# Dataset object
ds.df                                   # raw DataFrame
ds.clean_texts                          # lazy-parsed clean text Series
len(ds)                                 # document count
ds.cases()                              # deduplicated case-level DataFrame

# Filtering
ds.filter(...)                          # see Section 4.3
ds.search("keyword")                    # text search

# Entity extraction
ds.extract_all_citations()              # see Section 4.4

# Networks
ds.to_citation_network()                # shortcut for network.build_citation_network
ds.to_judge_network()                   # shortcut for network.build_judge_cooccurrence

# Panels
ds.to_judge_panel(freq="Y")            # shortcut for panel.build_judge_panel
ds.to_court_panel(freq="Q")            # shortcut for panel.build_court_panel

# Statistics (requires [stats] extra)
from court_il.stats import fixed_effects, summary_stats

# NLP (requires [nlp] extra)
ds.add_embeddings()                     # using default Legal-HeBERT
ds.add_embeddings(model_name="...")     # using custom model

# Visualization
ds.plot.cases_over_time()               # accessor-style, mirrors viz module
ds.plot.network(G)
```

---

## 6  Example Workflows

### 6.1  Quick Start — Load and Explore

```python
import court_il

ds = court_il.load()
print(f"Dataset: {len(ds)} documents, {ds.df['case_id'].nunique()} unique cases")
print(f"Year range: {ds.df['Year'].min()}–{ds.df['Year'].max()}")
print(f"Document types: {ds.df['Type'].value_counts().to_dict()}")

# Plot overview
ds.plot.cases_over_time(by="Type")
```

### 6.2  Research — Judge Behavior Over Time

```python
import court_il

ds = court_il.load()
criminal = ds.filter(mador="פלילי", year_range=(2000, 2020))

# Build judge panel
panel = criminal.to_judge_panel(freq="Y")

# Export for Stata/R
panel.to_csv("judge_year_panel.csv", encoding="utf-8-sig")

# Quick visualization
criminal.plot.judge_activity(top_n=10)
```

### 6.3  Network Analysis — Citation Patterns

```python
import court_il
import networkx as nx

ds = court_il.load()
ds_enriched = ds.extract_all_citations()

G = ds_enriched.to_citation_network()
print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

# Most cited cases
in_degrees = sorted(G.in_degree(), key=lambda x: x[1], reverse=True)[:20]
for case_id, deg in in_degrees:
    desc = G.nodes[case_id].get("case_desc", "unknown")
    print(f"  {desc}: cited {deg} times")

# Export for Gephi
nx.write_gexf(G, "citations.gexf")
```

### 6.4  NLP — Semantic Similarity Between Rulings

```python
import court_il
import numpy as np

ds = court_il.load()
recent = ds.filter(year_range=(2018, 2022), doc_type="פסק-דין")

# Compute embeddings
ds_emb = recent.add_embeddings()  # uses Legal-HeBERT by default

# Find most similar pair
from sklearn.metrics.pairwise import cosine_similarity
emb_matrix = np.stack(ds_emb.df["embedding"].values)
sim = cosine_similarity(emb_matrix)
np.fill_diagonal(sim, 0)
i, j = np.unravel_index(sim.argmax(), sim.shape)
print(f"Most similar: {ds_emb.df.iloc[i]['CaseDesc']} ↔ {ds_emb.df.iloc[j]['CaseDesc']}")
```

---

## 7  Design Principles

1. **Immutable operations.** Filters and transformations return new `CourtDataset` objects. The original is never mutated.

2. **Lazy computation.** Expensive operations (text cleaning, embeddings) are computed on first access and cached on the object. The user pays only for what they use.

3. **Pandas-native.** The `CourtDataset.df` attribute is always a standard `pandas.DataFrame`. Users can drop down to raw pandas at any time. The library adds convenience, not lock-in.

4. **Graceful degradation.** If optional dependencies are missing, the library should import without error and raise `ImportError` with a helpful message only when an optional feature is invoked.

5. **Hebrew-aware defaults.** Date formatting, text direction, and font configuration should account for Hebrew as the primary language.

6. **Reproducibility.** All random operations (sampling) require explicit seeds. All data transformations are deterministic.

---

## 8  Data Quality Notes for Implementers

These observations come from examining the actual dataset and are critical for correct implementation:

1. **HTML in `text` column:** The text field contains full HTML documents, often with Word-generated markup (`<style>` blocks, `mso-` prefixed CSS, `<font>` tags). The parser must handle this robustly — use BeautifulSoup's `get_text()` as a baseline, then clean up whitespace.

2. **Metadata sparsity:** The `meta_*` fields are populated for approximately 35% of records. Any analysis using these fields should document the coverage. The library should provide a `ds.metadata_coverage()` method that reports the fill rate for each column.

3. **List-as-string columns:** Six metadata columns store Python list representations as strings. The string format uses single quotes and square brackets: `"['name1', 'name2']"`. Use `ast.literal_eval()` for parsing. Some records may have malformed entries — handle gracefully.

4. **Duplicate documents:** A single case (`case_id`) may have multiple documents (judgments, decisions, orders). The `number_of_case_documents` field indicates how many documents belong to each case. The `ds.cases()` method should provide case-level deduplication (e.g., selecting the final judgment).

5. **Year vs. date fields:** `Year` is the filing year (from the case number). `VerdictDt`/`meta_verdict_dt` is when the ruling was issued. These can differ by years for long-running cases.

6. **Text length variance:** Document text ranges from under 1KB to over 160KB. Long documents are full judgments; short ones are procedural orders. The embedder must handle this range.

7. **Case number format:** Israeli case numbers follow the pattern `TYPE NUMBER/YY` where TYPE is a Hebrew abbreviation. The same case may appear with slight formatting variations (e.g., with or without spaces, quotes as `"` or `״`). Entity matching should normalize these.

---

## 9  Testing Strategy

1. **Unit tests** for each module, using a small fixture dataset (the provided `sample_cases_all.csv` with 100 rows).
2. **Integration tests** that load the full dataset and verify column types, date parsing, and list parsing.
3. **Regex entity tests** — maintain a hand-labeled set of ~50 citations and statute references. Verify regex extraction precision and recall.
4. **LLM NER tests** — mock `litellm.completion()` to test prompt construction, JSON response parsing, error handling, caching, and entity merging without making actual API calls. Include tests for malformed LLM responses (non-JSON, missing fields, markdown wrappers).
5. **Network construction tests** — verify that known citation pairs appear as edges, and that network metrics (node count, edge count) are within expected bounds on the sample data.
6. **NLP tests** — mock the HuggingFace model to test the chunking and embedding pipeline without requiring GPU.

---

## 10  Delivery Milestones

| Phase | Modules | Description |
|---|---|---|
| 1 — Core | `dataset`, `parsing`, `filters`, `utils` | Load, parse, query. Usable standalone. |
| 2 — Entities & Networks | `entities` (regex), `network`, `panel` | Regex citation extraction, graph construction, panel data. |
| 3 — LLM NER | `entities` (LLM NER via LiteLLM) | Full NER with LLM, caching, batch processing. |
| 4 — Statistics & NLP | `stats`, `nlp` | Econometric helpers, HuggingFace integration, embeddings. |
| 5 — Visualization | `viz` | Plot functions, Hebrew font support. |
| 6 — Polish | all | README, documentation, examples, PyPI packaging, CI/CD. |

---

## Appendix A: Case Type Abbreviations

For reference, common Israeli Supreme Court case type abbreviations:

| Abbreviation | Full Hebrew | English |
|---|---|---|
| בג"ץ | בית משפט גבוה לצדק | High Court of Justice petition |
| ע"א | ערעור אזרחי | Civil appeal |
| ע"פ | ערעור פלילי | Criminal appeal |
| רע"א | רשות ערעור אזרחי | Leave for civil appeal |
| דנ"א | דיון נוסף אזרחי | Further civil hearing |
| דנ"פ | דיון נוסף פלילי | Further criminal hearing |
| עע"מ | ערעור עניינים מנהליים | Administrative affairs appeal |
| בש"פ | בקשה בפלילי | Criminal motion |
| בר"ם | בקשת רשות ערעור מנהלי | Administrative appeal leave |

## Appendix B: Regex Patterns for Entity Extraction

```python
# Case citation pattern
CASE_CITATION_RE = r'([\u05D0-\u05EA"״]{2,6})\s+(\d{1,5})\s*/\s*(\d{2,4})'

# Statute reference pattern (basic)
STATUTE_REF_RE = r'(חוק|פקודת|תקנות|צו)\s+([\u05D0-\u05EA\s,\-()]+?)(?:,?\s*(?:התש[\u05D0-\u05EA"״]{1,4}[-–]\d{4}|[\d]{4}))?'

# Section reference
SECTION_REF_RE = r'סעיף\s+(\d+[\u05D0-\u05EA]?(?:\(\d+\))?)'

# Monetary amount pattern
MONEY_RE = r'([\d,]+(?:\.\d+)?)\s*(₪|ש"ח|שקלים?\s*(?:חדשים)?|דולר|אירו|\$|€|USD|ILS|EUR)'
```

These patterns are starting points. The implementer should validate against actual document text and refine iteratively.

## Appendix C: LLM NER System Prompt

The full system prompt for LLM-based NER is maintained in `NER_LLM_PROMPT.md` at the repository root. The prompt instructs the LLM to return a JSON array of entity objects with `entity_type`, `text`, `start_offset`, and `end_offset` fields. See Section 4.4.3 for the complete prompt text and configuration details.

Post-processing steps for LLM responses:

1. Strip markdown code block wrappers (`` ```json ... ``` ``) if present.
2. Parse as JSON array; non-array responses yield an empty list.
3. Each object must have `entity_type` and `text` to be accepted.
4. Extra fields are stored in `Entity.metadata`.
5. Results are cached by `document_hash` + `LLM_MODEL` to avoid redundant API calls.
