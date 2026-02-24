# court-il

[![PyPI](https://img.shields.io/pypi/v/court-il)](https://pypi.org/project/court-il/)
[![Python](https://img.shields.io/pypi/pyversions/court-il)](https://pypi.org/project/court-il/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Python library providing researcher-friendly access to ~750,000 Israeli Supreme Court documents from the [HuggingFace dataset](https://huggingface.co/datasets/LevMuchnik/SupremeCourtOfIsrael). Built for legal researchers, political scientists, and computational law practitioners.

## Installation

```bash
# Core library
pip install court-il

# With NLP support (Legal-HeBERT embeddings)
pip install court-il[nlp]

# With statistics support (panel regressions, trend tests)
pip install court-il[stats]

# With LLM-based NER (via LiteLLM)
pip install court-il[ner]

# Everything
pip install court-il[all]
```

> **Tip:** [uv](https://docs.astral.sh/uv/) is recommended but not required. Works with standard `pip` too.

## Quick Start

```python
import court_il

ds = court_il.load()  # Downloads and caches from HuggingFace
print(f"{len(ds)} documents, {ds.df['case_id'].nunique()} cases")

# Filter to criminal judgments from 2010–2020
criminal = ds.filter(mador="פלילי", year_range=(2010, 2020), doc_type="פסק-דין")

# Extract citations and build a network
enriched = criminal.extract_all_citations()
G = enriched.to_citation_network()
print(f"Citation network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Build a judge panel for econometric analysis
panel = criminal.to_judge_panel(freq="Y")
panel.to_csv("judge_panel.csv", encoding="utf-8-sig")
```

## Features

| Module | Description | Example Notebook |
|--------|-------------|------------------|
| **dataset** | Load, cache, sample, and access the dataset | `01_quick_start.ipynb` |
| **filters** | Chainable filters by type, year, judge, mador, text | `01_quick_start.ipynb` |
| **entities** | Regex extraction of citations, statutes, money | `05_ner_entities.ipynb` |
| **entities (LLM)** | Full NER via LiteLLM (10 entity types) | `05_ner_entities.ipynb` |
| **network** | Citation, judge, lawyer, statute networks (NetworkX) | `02_network_analysis.ipynb` |
| **panel** | Judge-year, court-quarter, subject-year panels | `03_panel_regression.ipynb` |
| **stats** | Mann-Kendall, t-tests, fixed effects, DiD | `03_panel_regression.ipynb` |
| **nlp** | Legal-HeBERT embeddings, NER, classification | `04_nlp_embeddings.ipynb` |
| **viz** | Matplotlib plots with Hebrew font support | All notebooks |

## NER Configuration

For LLM-based named entity recognition, create a `.env` file:

```dotenv
LLM_MODEL=claude-sonnet-4-20250514
LLM_API_KEY=sk-...
```

Or configure programmatically:

```python
from court_il.entities import configure_llm
configure_llm(model="claude-sonnet-4-20250514", api_key="sk-...")
```

## Dataset

The dataset contains ~750,000 documents from the Israeli Supreme Court with 44 columns including:

- **Document text** (raw HTML) — automatically cleaned to plain text
- **Case metadata** — case number, type, year, parties, judges, lawyers
- **Subject classification** — legal division (mador), matter type (inyan)
- **Dates** — filing date, verdict date

See the [HuggingFace dataset page](https://huggingface.co/datasets/LevMuchnik/SupremeCourtOfIsrael) for full details.

## Citation

```bibtex
@software{court_il,
  title  = {court-il: Python Library for Israeli Supreme Court Data},
  author = {Lev Muchnik},
  year   = {2026},
  url    = {https://github.com/LevMuchnik/court-il}
}
```

## License

MIT

## Contributing

```bash
git clone https://github.com/LevMuchnik/court-il.git
cd court-il
uv sync --all-extras
uv run pytest
```
