# NER LLM Prompt

The system prompt sent to the LLM for Named Entity Recognition analysis of Israeli court documents.

**Source:** `backend/app/services/ner_service.py` — `SYSTEM_PROMPT`

---

## System Prompt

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

## User Message

The user message contains the document's full text (Hebrew), truncated to `LLM_MAX_INPUT_TOKENS` if configured (default heuristic: `max_tokens × 3` characters for Hebrew).

## Expected Response Format

A JSON array of entity objects:

```json
[
  {
    "entity_type": "PERSON",
    "text": "חנן מלצר",
    "start_offset": 142,
    "end_offset": 151
  },
  {
    "entity_type": "LAW_REF",
    "text": "סעיף 34 לחוק החוזים",
    "start_offset": 580,
    "end_offset": 600
  },
  {
    "entity_type": "CASE_REF",
    "text": "בג\"ץ 5100/94",
    "start_offset": 1203,
    "end_offset": 1216
  }
]
```

## LLM Configuration

| Parameter | Env Variable | Default | Description |
|-----------|-------------|---------|-------------|
| Model | `LLM_MODEL` | `claude-sonnet-4-20250514` | LLM model identifier (via LiteLLM) |
| API Key | `LLM_API_KEY` | — | Provider API key (required) |
| API Base | `LLM_API_BASE` | Provider default | Custom API base URL (e.g. Azure, local) |
| Max Output Tokens | `LLM_MAX_TOKENS` | Provider default | Max tokens in LLM response |
| Temperature | `LLM_TEMPERATURE` | Provider default | Sampling temperature (0.0 recommended) |
| Max Input Tokens | `LLM_MAX_INPUT_TOKENS` | Unlimited | Truncation threshold for document text |
| Top-P | `LLM_TOP_P` | Provider default | Nucleus sampling parameter |
| Timeout | `LLM_TIMEOUT` | Provider default | Request timeout in seconds |

## Post-Processing

1. Response is stripped of markdown code block wrappers (`` ```json ... ``` ``) if present
2. Parsed as JSON array; non-array responses are treated as empty
3. Each object must have `entity_type` and `text` fields to be accepted
4. Extra fields beyond the core four are stored as `metadata_json` in the database
5. Results are cached — subsequent requests return stored entities without re-calling the LLM
