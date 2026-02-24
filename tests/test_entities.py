"""Tests for court_il.entities (regex extraction)."""

from __future__ import annotations

from court_il.entities import (
    Entity,
    extract_all_regex,
    extract_citations,
    extract_citations_batch,
    extract_money,
    extract_statute_refs,
)


class TestEntity:
    def test_frozen(self):
        e = Entity(entity_type="CASE_REF", text="test", source="regex")
        try:
            e.entity_type = "OTHER"  # type: ignore[misc]
            assert False, "Should be frozen"
        except AttributeError:
            pass

    def test_defaults(self):
        e = Entity(entity_type="CASE_REF", text="test")
        assert e.start_offset is None
        assert e.end_offset is None
        assert e.confidence is None
        assert e.metadata is None
        assert e.source == "regex"


class TestExtractCitations:
    def test_standard_citation(self):
        text = 'כפי שנפסק בבג"ץ 1234/05 ובע"א 5678/99'
        results = extract_citations(text)
        assert len(results) == 2
        assert results[0].entity_type == "CASE_REF"
        assert "1234/05" in results[0].text
        assert "5678/99" in results[1].text

    def test_gershayim_variant(self):
        text = "בג״ץ 1000/02"
        results = extract_citations(text)
        assert len(results) == 1
        assert "1000/02" in results[0].text

    def test_rw_a_citation(self):
        text = 'רע"א 4905/98'
        results = extract_citations(text)
        assert len(results) == 1

    def test_no_citations(self):
        text = "אין כאן הפניות"
        assert extract_citations(text) == []

    def test_offsets(self):
        text = 'ראה בג"ץ 100/05 לעניין'
        results = extract_citations(text)
        assert len(results) == 1
        e = results[0]
        assert e.start_offset is not None
        assert text[e.start_offset : e.end_offset] == e.text

    def test_source_is_regex(self):
        text = 'ע"פ 2831/95'
        results = extract_citations(text)
        assert results[0].source == "regex"


class TestExtractStatuteRefs:
    def test_basic_law(self):
        text = "חוק העונשין"
        results = extract_statute_refs(text)
        assert len(results) >= 1
        assert results[0].entity_type == "LAW_REF"

    def test_ordinance(self):
        text = "פקודת הנזיקין"
        results = extract_statute_refs(text)
        assert len(results) >= 1

    def test_regulations(self):
        text = "תקנות סדר הדין האזרחי"
        results = extract_statute_refs(text)
        assert len(results) >= 1

    def test_no_statutes(self):
        text = "אין כאן חוקים"
        # "חוקים" alone won't match the pattern which requires "חוק" + following name
        assert len(extract_statute_refs(text)) == 0


class TestExtractMoney:
    def test_shekel(self):
        text = "500,000 ₪"
        results = extract_money(text)
        assert len(results) == 1
        assert results[0].entity_type == "MONEY"
        assert results[0].metadata["currency"] == "ILS"
        assert results[0].metadata["amount"] == 500000.0

    def test_shach(self):
        text = 'סך של 1,000,000 ש"ח'
        results = extract_money(text)
        assert len(results) == 1
        assert results[0].metadata["currency"] == "ILS"

    def test_dollar(self):
        text = "50,000 דולר"
        results = extract_money(text)
        assert len(results) == 1
        assert results[0].metadata["currency"] == "USD"

    def test_euro(self):
        text = "10,000 €"
        results = extract_money(text)
        assert len(results) == 1
        assert results[0].metadata["currency"] == "EUR"

    def test_no_money(self):
        assert extract_money("אין סכומים כאן") == []


class TestExtractAllRegex:
    def test_combined(self):
        text = 'בפסק הדין בג"ץ 100/05 נפסקו 50,000 ₪ לפי חוק הנזיקין'
        results = extract_all_regex(text)
        types = {e.entity_type for e in results}
        assert "CASE_REF" in types
        assert "MONEY" in types
        assert "LAW_REF" in types


class TestBatch:
    def test_citations_batch(self, sample_ds):
        _ = sample_ds.clean_texts
        results = extract_citations_batch(sample_ds.df)
        assert len(results) == len(sample_ds)
        # Each value should be a list
        for val in results:
            assert isinstance(val, list)
