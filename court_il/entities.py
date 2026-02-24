"""Entity extraction: regex + LLM-based NER."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Entity dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Entity:
    """A single extracted entity from a court document."""

    entity_type: str
    text: str
    start_offset: int | None = None
    end_offset: int | None = None
    confidence: float | None = None
    metadata: dict | None = None
    source: str = "regex"


# ---------------------------------------------------------------------------
# Compiled regex patterns (Appendix B of spec)
# ---------------------------------------------------------------------------

CASE_CITATION_RE = re.compile(
    r'([\u05D0-\u05EA"״\u05F3]{2,6})\s+(\d{1,5})\s*/\s*(\d{2,4})'
)

STATUTE_REF_RE = re.compile(
    r"(חוק|פקודת|תקנות|צו)\s+"
    r"([\u05D0-\u05EA\s,\-()]+?)"
    r"(?:,?\s*(?:התש[\u05D0-\u05EA\"״]{1,4}[-–]\d{4}|\d{4}))?",
)

SECTION_REF_RE = re.compile(r"סעיף\s+(\d+[\u05D0-\u05EA]?(?:\(\d+\))?)")

MONEY_RE = re.compile(
    r'([\d,]+(?:\.\d+)?)\s*(₪|ש"ח|שקלים?\s*(?:חדשים)?|דולר|אירו|\$|€|USD|ILS|EUR)'
)

CURRENCY_MAP = {
    "₪": "ILS",
    'ש"ח': "ILS",
    "שקל": "ILS",
    "שקלים": "ILS",
    "שקלים חדשים": "ILS",
    "שקל חדש": "ILS",
    "דולר": "USD",
    "$": "USD",
    "USD": "USD",
    "אירו": "EUR",
    "€": "EUR",
    "EUR": "EUR",
    "ILS": "ILS",
}

# ---------------------------------------------------------------------------
# Regex extraction functions
# ---------------------------------------------------------------------------


def extract_citations(text: str) -> list[Entity]:
    """Extract case citation entities from text using regex."""
    entities = []
    for m in CASE_CITATION_RE.finditer(text):
        entities.append(
            Entity(
                entity_type="CASE_REF",
                text=m.group(0),
                start_offset=m.start(),
                end_offset=m.end(),
                confidence=1.0,
                source="regex",
            )
        )
    return entities


def extract_statute_refs(text: str) -> list[Entity]:
    """Extract statute/law reference entities from text using regex."""
    entities = []
    for m in STATUTE_REF_RE.finditer(text):
        full_text = m.group(0).strip()
        # Try to capture a following section reference
        remainder = text[m.end() :]
        section_match = SECTION_REF_RE.match(remainder.lstrip(",").lstrip())
        meta: dict[str, Any] = {"law_name": m.group(2).strip()}
        if section_match:
            meta["section"] = section_match.group(1)

        entities.append(
            Entity(
                entity_type="LAW_REF",
                text=full_text,
                start_offset=m.start(),
                end_offset=m.end(),
                confidence=1.0,
                metadata=meta,
                source="regex",
            )
        )
    return entities


def extract_money(text: str) -> list[Entity]:
    """Extract monetary amount entities from text using regex."""
    entities = []
    for m in MONEY_RE.finditer(text):
        amount_str = m.group(1).replace(",", "")
        currency_raw = m.group(2).strip()
        currency = CURRENCY_MAP.get(currency_raw, currency_raw)
        try:
            amount = float(amount_str)
        except ValueError:
            amount = None
        entities.append(
            Entity(
                entity_type="MONEY",
                text=m.group(0),
                start_offset=m.start(),
                end_offset=m.end(),
                confidence=1.0,
                metadata={"currency": currency, "amount": amount},
                source="regex",
            )
        )
    return entities


def extract_all_regex(text: str) -> list[Entity]:
    """Run all regex extractors on text."""
    return extract_citations(text) + extract_statute_refs(text) + extract_money(text)


# ---------------------------------------------------------------------------
# Batch extraction
# ---------------------------------------------------------------------------


def extract_citations_batch(df: pd.DataFrame) -> pd.Series:
    """Extract case citations from each row's clean_text."""
    col = "clean_text" if "clean_text" in df.columns else "text"
    return df[col].apply(lambda x: extract_citations(str(x)) if pd.notna(x) else [])


def extract_statute_refs_batch(df: pd.DataFrame) -> pd.Series:
    """Extract statute references from each row's clean_text."""
    col = "clean_text" if "clean_text" in df.columns else "text"
    return df[col].apply(lambda x: extract_statute_refs(str(x)) if pd.notna(x) else [])


# ---------------------------------------------------------------------------
# LLM-based NER (requires [ner] extra)
# ---------------------------------------------------------------------------

NER_SYSTEM_PROMPT = """You are a legal NER system for Israeli court documents in Hebrew.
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
Return ONLY valid JSON, no other text."""

_VALID_ENTITY_TYPES = {
    "PERSON",
    "ORG",
    "COURT",
    "LAW_REF",
    "CASE_REF",
    "MONEY",
    "DATE",
    "LOCATION",
    "LEGAL_TERM",
    "ROLE",
}

# Module-level programmatic config (overrides env vars)
_llm_config: dict[str, Any] = {}


def configure_llm(**kwargs: Any) -> None:
    """Set LLM configuration programmatically.

    Supported keys: model, api_key, api_base, temperature, max_tokens,
                    max_input_tokens, top_p, timeout
    """
    _llm_config.update(kwargs)


def _get_llm_config() -> dict[str, Any]:
    """Merge config: programmatic > env vars > defaults."""
    config: dict[str, Any] = {}

    # Model
    config["model"] = _llm_config.get(
        "model", os.environ.get("LLM_MODEL", "claude-sonnet-4-20250514")
    )
    config["api_key"] = _llm_config.get("api_key", os.environ.get("LLM_API_KEY"))

    # Optional params
    api_base = _llm_config.get("api_base", os.environ.get("LLM_API_BASE"))
    if api_base:
        config["api_base"] = api_base

    for key, env_key, cast in [
        ("temperature", "LLM_TEMPERATURE", float),
        ("max_tokens", "LLM_MAX_TOKENS", int),
        ("top_p", "LLM_TOP_P", float),
        ("timeout", "LLM_TIMEOUT", int),
    ]:
        val = _llm_config.get(key, os.environ.get(env_key))
        if val is not None and str(val).strip():
            try:
                config[key] = cast(val)
            except (ValueError, TypeError):
                pass

    config["max_input_tokens"] = int(
        _llm_config.get(
            "max_input_tokens", os.environ.get("LLM_MAX_INPUT_TOKENS", "0")
        )
        or 0
    )

    return config


def _truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate text to max_chars. Returns (text, was_truncated)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    logger.warning("Truncating document from %d to %d chars", len(text), max_chars)
    return text[:max_chars], True


def _parse_llm_response(response_text: str) -> list[dict]:
    """Parse LLM response into a list of entity dicts.

    Handles markdown code block wrappers and validates required fields.
    """
    text = response_text.strip()

    # Strip markdown code block wrappers
    if text.startswith("```"):
        lines = text.splitlines()
        # Remove first line (```json or ```)
        lines = lines[1:]
        # Remove last line if it's ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Failed to parse LLM response as JSON")
        return []

    if not isinstance(data, list):
        logger.warning("LLM response is not a JSON array")
        return []

    valid = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if "entity_type" not in item or "text" not in item:
            continue
        if item["entity_type"] not in _VALID_ENTITY_TYPES:
            continue
        valid.append(item)

    return valid


def extract_entities_llm(
    text: str,
    *,
    model: str | None = None,
    cache_dir: str | Path | None = None,
    document_hash: str | None = None,
) -> list[Entity]:
    """Extract entities from text using an LLM via LiteLLM.

    Args:
        text: Clean text to analyze.
        model: Override model name.
        cache_dir: Directory for caching results.
        document_hash: Hash for cache key. Computed from text if not provided.
    """
    from court_il.utils import require_extra

    require_extra("litellm", "ner")
    import litellm

    config = _get_llm_config()
    if model:
        config["model"] = model

    # Check cache
    if document_hash is None:
        document_hash = hashlib.sha256(text.encode()).hexdigest()

    cache_path = _get_cache_dir(cache_dir)
    cached = _load_cached(cache_path, document_hash, config["model"])
    if cached is not None:
        return cached

    # Truncate if needed
    model_name = config["model"]
    max_input = config.pop("max_input_tokens", 0)
    text_to_send, _ = _truncate_text(text, max_input)

    # Build LiteLLM call params
    call_params: dict[str, Any] = {
        "model": config.pop("model"),
        "messages": [
            {"role": "system", "content": NER_SYSTEM_PROMPT},
            {"role": "user", "content": text_to_send},
        ],
    }

    # Add optional params
    api_key = config.pop("api_key", None)
    if api_key:
        call_params["api_key"] = api_key
    api_base = config.pop("api_base", None)
    if api_base:
        call_params["api_base"] = api_base
    for k in ["temperature", "max_tokens", "top_p", "timeout"]:
        if k in config:
            call_params[k] = config[k]

    response = litellm.completion(**call_params)
    if not response.choices:
        logger.warning("LLM returned no choices")
        return []
    response_text = response.choices[0].message.content or ""

    parsed = _parse_llm_response(response_text)

    entities = []
    for item in parsed:
        meta = {
            k: v
            for k, v in item.items()
            if k not in ("entity_type", "text", "start_offset", "end_offset")
        }
        entities.append(
            Entity(
                entity_type=item["entity_type"],
                text=item["text"],
                start_offset=item.get("start_offset"),
                end_offset=item.get("end_offset"),
                confidence=None,
                metadata=meta or None,
                source="llm",
            )
        )

    # Save to cache
    _save_cache(cache_path, document_hash, model_name, entities)

    return entities


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

_DEFAULT_NER_CACHE = Path.home() / ".cache" / "court_il" / "ner"


def _get_cache_dir(cache_dir: str | Path | None) -> Path:
    path = Path(cache_dir) if cache_dir else _DEFAULT_NER_CACHE
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cache_key(document_hash: str, model: str) -> str:
    return hashlib.sha256(f"{document_hash}:{model}".encode()).hexdigest()


def _load_cached(
    cache_dir: Path, document_hash: str, model: str
) -> list[Entity] | None:
    key = _cache_key(document_hash, model)
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [
            Entity(
                entity_type=e["entity_type"],
                text=e["text"],
                start_offset=e.get("start_offset"),
                end_offset=e.get("end_offset"),
                confidence=e.get("confidence"),
                metadata=e.get("metadata"),
                source=e.get("source", "llm"),
            )
            for e in data
        ]
    except Exception:
        return None


def _save_cache(
    cache_dir: Path, document_hash: str, model: str, entities: list[Entity]
) -> None:
    key = _cache_key(document_hash, model)
    path = cache_dir / f"{key}.json"
    data = [
        {
            "entity_type": e.entity_type,
            "text": e.text,
            "start_offset": e.start_offset,
            "end_offset": e.end_offset,
            "confidence": e.confidence,
            "metadata": e.metadata,
            "source": e.source,
        }
        for e in entities
    ]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Batch LLM extraction
# ---------------------------------------------------------------------------


def extract_entities_llm_batch(
    ds,
    *,
    max_concurrent: int = 5,
    cache_dir: str | Path | None = None,
    skip_cached: bool = True,
    progress: bool = True,
) -> pd.Series:
    """Run LLM NER on all documents in a CourtDataset.

    Args:
        ds: A CourtDataset instance (must have clean_text column).
        max_concurrent: Max concurrent LLM calls (currently sequential).
        cache_dir: Cache directory for results.
        skip_cached: Skip documents already cached.
        progress: Show progress bar.

    Returns:
        A Series of list[Entity] aligned with ds.df.
    """
    df = ds.df
    col = "clean_text" if "clean_text" in df.columns else "text"

    results = []
    iterator = df.iterrows()
    if progress:
        iterator = tqdm(iterator, total=len(df), desc="LLM NER")

    for idx, row in iterator:
        text = str(row.get(col, ""))
        doc_hash = str(row.get("document_hash", ""))
        if not doc_hash:
            doc_hash = hashlib.sha256(text.encode()).hexdigest()

        try:
            entities = extract_entities_llm(
                text, cache_dir=cache_dir, document_hash=doc_hash
            )
        except Exception as e:
            logger.warning("LLM NER failed for doc %s: %s", idx, e)
            entities = []
        results.append(entities)

    return pd.Series(results, index=df.index)


# ---------------------------------------------------------------------------
# Merge regex + LLM
# ---------------------------------------------------------------------------


def _span_overlap(e1: Entity, e2: Entity) -> float:
    """Compute character offset overlap ratio between two entities."""
    if (
        e1.start_offset is None
        or e1.end_offset is None
        or e2.start_offset is None
        or e2.end_offset is None
    ):
        # Fall back to text comparison
        return 1.0 if e1.text == e2.text else 0.0

    start = max(e1.start_offset, e2.start_offset)
    end = min(e1.end_offset, e2.end_offset)
    overlap = max(0, end - start)

    span1 = e1.end_offset - e1.start_offset
    span2 = e2.end_offset - e2.start_offset
    if span1 == 0 and span2 == 0:
        return 1.0
    return overlap / max(span1, span2)


def merge_entities(
    regex_entities: list[Entity], llm_entities: list[Entity]
) -> list[Entity]:
    """Merge regex and LLM entities, deduplicating by >50% span overlap.

    When overlap is detected, prefer the LLM result (richer metadata).
    """
    merged: list[Entity] = list(llm_entities)

    for r_ent in regex_entities:
        is_dup = False
        for l_ent in llm_entities:
            if r_ent.entity_type == l_ent.entity_type:
                if _span_overlap(r_ent, l_ent) > 0.5:
                    is_dup = True
                    break
        if not is_dup:
            merged.append(r_ent)

    return merged
