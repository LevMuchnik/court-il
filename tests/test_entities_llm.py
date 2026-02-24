"""Tests for court_il.entities LLM NER (all tests mock litellm.completion)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from court_il.entities import (
    Entity,
    _get_llm_config,
    _parse_llm_response,
    _span_overlap,
    _truncate_text,
    configure_llm,
    extract_entities_llm,
    merge_entities,
    _llm_config,
)


@pytest.fixture(autouse=True)
def _reset_llm_config():
    """Reset module-level config between tests."""
    _llm_config.clear()
    yield
    _llm_config.clear()


class TestConfigureLlm:
    def test_programmatic(self):
        configure_llm(model="test-model", api_key="test-key")
        config = _get_llm_config()
        assert config["model"] == "test-model"
        assert config["api_key"] == "test-key"

    def test_env_vars(self, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "env-model")
        monkeypatch.setenv("LLM_API_KEY", "env-key")
        config = _get_llm_config()
        assert config["model"] == "env-model"
        assert config["api_key"] == "env-key"

    def test_programmatic_overrides_env(self, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "env-model")
        configure_llm(model="prog-model")
        config = _get_llm_config()
        assert config["model"] == "prog-model"

    def test_optional_params(self):
        configure_llm(temperature=0.5, max_tokens=1024)
        config = _get_llm_config()
        assert config["temperature"] == 0.5
        assert config["max_tokens"] == 1024


class TestParseLlmResponse:
    def test_valid_json(self):
        response = json.dumps([
            {"entity_type": "PERSON", "text": "חנן מלצר", "start_offset": 0, "end_offset": 9}
        ])
        result = _parse_llm_response(response)
        assert len(result) == 1
        assert result[0]["entity_type"] == "PERSON"

    def test_markdown_wrapped(self):
        response = '```json\n[{"entity_type": "ORG", "text": "בנק לאומי"}]\n```'
        result = _parse_llm_response(response)
        assert len(result) == 1
        assert result[0]["entity_type"] == "ORG"

    def test_invalid_json(self):
        result = _parse_llm_response("this is not json")
        assert result == []

    def test_not_array(self):
        result = _parse_llm_response('{"entity_type": "PERSON", "text": "x"}')
        assert result == []

    def test_missing_fields(self):
        response = json.dumps([
            {"entity_type": "PERSON"},  # missing text
            {"text": "hello"},  # missing entity_type
            {"entity_type": "PERSON", "text": "valid"},
        ])
        result = _parse_llm_response(response)
        assert len(result) == 1
        assert result[0]["text"] == "valid"

    def test_invalid_entity_type(self):
        response = json.dumps([
            {"entity_type": "INVALID_TYPE", "text": "test"},
            {"entity_type": "PERSON", "text": "valid"},
        ])
        result = _parse_llm_response(response)
        assert len(result) == 1


class TestTruncateText:
    def test_no_truncation(self):
        text, was = _truncate_text("hello", 100)
        assert text == "hello"
        assert was is False

    def test_truncation(self):
        text, was = _truncate_text("hello world", 5)
        assert text == "hello"
        assert was is True

    def test_zero_max(self):
        text, was = _truncate_text("hello", 0)
        assert text == "hello"
        assert was is False


class TestExtractEntitiesLlm:
    @patch("litellm.completion")
    def test_basic_extraction(self, mock_completion):
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content=json.dumps([
                {"entity_type": "PERSON", "text": "חנן מלצר", "start_offset": 0, "end_offset": 9}
            ])))
        ]
        mock_completion.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            configure_llm(model="test", api_key="key")
            result = extract_entities_llm("חנן מלצר שופט", cache_dir=tmpdir)
            assert len(result) == 1
            assert result[0].entity_type == "PERSON"
            assert result[0].source == "llm"

    @patch("litellm.completion")
    def test_cache_roundtrip(self, mock_completion):
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content=json.dumps([
                {"entity_type": "ORG", "text": "בנק לאומי"}
            ])))
        ]
        mock_completion.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmpdir:
            configure_llm(model="test", api_key="key")
            text = "בנק לאומי הוא בנק"
            # First call — actually calls LLM
            r1 = extract_entities_llm(text, cache_dir=tmpdir)
            assert mock_completion.call_count == 1

            # Second call — should use cache
            r2 = extract_entities_llm(text, cache_dir=tmpdir)
            assert mock_completion.call_count == 1  # not called again
            assert len(r2) == 1
            assert r2[0].entity_type == "ORG"


class TestSpanOverlap:
    def test_full_overlap(self):
        e1 = Entity("CASE_REF", "test", 0, 10)
        e2 = Entity("CASE_REF", "test", 0, 10)
        assert _span_overlap(e1, e2) == 1.0

    def test_no_overlap(self):
        e1 = Entity("CASE_REF", "a", 0, 5)
        e2 = Entity("CASE_REF", "b", 10, 15)
        assert _span_overlap(e1, e2) == 0.0

    def test_partial_overlap(self):
        e1 = Entity("CASE_REF", "a", 0, 10)
        e2 = Entity("CASE_REF", "b", 5, 15)
        overlap = _span_overlap(e1, e2)
        assert 0.0 < overlap < 1.0

    def test_none_offsets_same_text(self):
        e1 = Entity("CASE_REF", "same")
        e2 = Entity("CASE_REF", "same")
        assert _span_overlap(e1, e2) == 1.0

    def test_none_offsets_diff_text(self):
        e1 = Entity("CASE_REF", "a")
        e2 = Entity("CASE_REF", "b")
        assert _span_overlap(e1, e2) == 0.0


class TestMergeEntities:
    def test_no_overlap(self):
        regex = [Entity("CASE_REF", "a", 0, 5, source="regex")]
        llm = [Entity("PERSON", "b", 10, 15, source="llm")]
        merged = merge_entities(regex, llm)
        assert len(merged) == 2

    def test_overlap_prefers_llm(self):
        regex = [Entity("CASE_REF", 'בג"ץ 100/05', 0, 12, source="regex")]
        llm = [Entity("CASE_REF", 'בג"ץ 100/05', 0, 12, confidence=0.9, source="llm")]
        merged = merge_entities(regex, llm)
        assert len(merged) == 1
        assert merged[0].source == "llm"

    def test_different_types_no_dedup(self):
        regex = [Entity("CASE_REF", "text", 0, 10, source="regex")]
        llm = [Entity("LAW_REF", "text", 0, 10, source="llm")]
        merged = merge_entities(regex, llm)
        assert len(merged) == 2
