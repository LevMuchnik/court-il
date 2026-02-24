"""Tests for court_il.parsing."""

from __future__ import annotations

import pandas as pd

from court_il.parsing import (
    LIST_COLUMNS,
    html_to_text,
    normalize_dates,
    parse_all_meta_lists,
    parse_meta_list,
)


class TestHtmlToText:
    def test_basic_html(self):
        html = "<p>Hello <b>World</b></p>"
        result = html_to_text(html)
        assert "Hello World" in result

    def test_none_input(self):
        assert html_to_text(None) == ""

    def test_empty_string(self):
        assert html_to_text("") == ""

    def test_strips_style(self):
        html = "<style>.mso-font { color: red; }</style><p>Content</p>"
        result = html_to_text(html)
        assert "mso-font" not in result
        assert "Content" in result

    def test_strips_script(self):
        html = "<script>alert('x')</script><p>Text</p>"
        result = html_to_text(html)
        assert "alert" not in result
        assert "Text" in result

    def test_preserves_hebrew(self):
        html = "<p>בית המשפט העליון</p>"
        result = html_to_text(html)
        assert "בית המשפט העליון" in result

    def test_paragraph_newlines(self):
        html = "<p>First</p><p>Second</p>"
        result = html_to_text(html)
        assert "First" in result
        assert "Second" in result
        # Should have some separation
        assert result.index("Second") > result.index("First")

    def test_word_mso_markup(self):
        html = """
        <html><head>
        <style>p.MsoNormal { mso-style-name: Normal; font-family: "David"; }</style>
        </head><body>
        <p class="MsoNormal"><span style="font-family: David">פסק דין</span></p>
        <p class="MsoNormal"><font face="David">תוכן המסמך</font></p>
        </body></html>
        """
        result = html_to_text(html)
        assert "פסק דין" in result
        assert "תוכן המסמך" in result
        assert "MsoNormal" not in result
        assert "mso-style-name" not in result

    def test_collapses_whitespace(self):
        html = "<p>  too   many    spaces  </p>"
        result = html_to_text(html)
        assert "too many spaces" in result


class TestParseMetaList:
    def test_valid(self):
        assert parse_meta_list("['a', 'b']") == ["a", "b"]

    def test_none(self):
        assert parse_meta_list(None) is None

    def test_malformed(self):
        result = parse_meta_list("not a list")
        assert result == ["not a list"]


class TestParseAllMetaLists:
    def test_parses_columns(self, sample_df):
        df = sample_df.copy()
        parse_all_meta_lists(df)
        for col in LIST_COLUMNS:
            if col in df.columns:
                for val in df[col].dropna():
                    assert isinstance(val, list), f"{col} has non-list value: {val!r}"


class TestNormalizeDates:
    def test_converts_dates(self, sample_df):
        df = sample_df.copy()
        normalize_dates(df)
        if "VerdictDt" in df.columns:
            non_null = df["VerdictDt"].dropna()
            if len(non_null) > 0:
                assert pd.api.types.is_datetime64_any_dtype(df["VerdictDt"])
