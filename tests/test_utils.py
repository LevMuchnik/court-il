"""Tests for court_il.utils."""

from __future__ import annotations

import pandas as pd
import pytest

from court_il.utils import (
    normalize_case_number,
    normalize_hebrew,
    parse_date,
    require_extra,
    safe_literal_eval,
)


class TestParseDate:
    def test_none(self):
        assert parse_date(None) is None

    def test_nan(self):
        assert parse_date(float("nan")) is None

    def test_string_date(self):
        result = parse_date("2020-01-15")
        assert isinstance(result, pd.Timestamp)
        assert result.year == 2020

    def test_datetime_string(self):
        result = parse_date("2010-10-20 20:00:00")
        assert result.year == 2010
        assert result.month == 10

    def test_timestamp_passthrough(self):
        ts = pd.Timestamp("2020-06-01")
        assert parse_date(ts) is ts

    def test_invalid(self):
        assert parse_date("not-a-date") is None


class TestNormalizeHebrew:
    def test_gershayim(self):
        assert normalize_hebrew('בג״ץ') == 'בג"ץ'

    def test_geresh(self):
        assert normalize_hebrew("ע׳") == "ע'"

    def test_strip_niqqud(self):
        # shva under bet
        result = normalize_hebrew("בְּ")
        assert result == "ב"

    def test_collapse_whitespace(self):
        assert normalize_hebrew("hello   world") == "hello world"


class TestNormalizeCaseNumber:
    def test_standard(self):
        assert normalize_case_number('בג"ץ 1234/05') == 'בג"ץ 1234/05'

    def test_gershayim(self):
        assert normalize_case_number("בג״ץ 1234/05") == 'בג"ץ 1234/05'

    def test_extra_spaces(self):
        assert normalize_case_number('בג"ץ  1234 / 05') == 'בג"ץ 1234/05'

    def test_no_match(self):
        assert normalize_case_number("some text") == "some text"


class TestSafeLiteralEval:
    def test_valid_list(self):
        assert safe_literal_eval("['a', 'b']") == ["a", "b"]

    def test_none(self):
        assert safe_literal_eval(None) is None

    def test_nan(self):
        assert safe_literal_eval(float("nan")) is None

    def test_empty_string(self):
        assert safe_literal_eval("") is None

    def test_plain_string(self):
        assert safe_literal_eval("hello") == ["hello"]

    def test_already_list(self):
        assert safe_literal_eval(["x"]) == ["x"]

    def test_single_element_list(self):
        assert safe_literal_eval("['only']") == ["only"]

    def test_malformed(self):
        # Malformed bracket — should wrap as string
        result = safe_literal_eval("['unclosed")
        assert result == ["['unclosed"]

    def test_numeric(self):
        assert safe_literal_eval("42") == ["42"]


class TestRequireExtra:
    def test_success(self):
        require_extra("os", "dev")  # os always exists

    def test_failure(self):
        with pytest.raises(ImportError, match="nonexistent_pkg_xyz"):
            require_extra("nonexistent_pkg_xyz", "test")
