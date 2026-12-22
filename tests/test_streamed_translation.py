"""Tests for the /text SSE streaming translation support.

Exercises the SSE parsing, blank-page / no-text regressions, and the
end-to-end `translate_one` TEXT branch, using canned SSE payloads instead of
a live Zia server. This is the first test module in the repo to mock HTTP
calls, via `unittest.mock` and a minimal fake `requests.Response`.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from src.pipeline.evaluation import split_markdown_pages
from src.pipeline.translation import (
    OutputFormat,
    TranslationStreamError,
    build_markdown_from_pages,
    collect_text_translation,
    parse_sse_stream,
    translate_one,
)


def _sse_lines(events: list[tuple[str, dict]]) -> list[str]:
    """Build raw SSE lines (as returned by Response.iter_lines) from a list
    of ``(event, payload)`` tuples."""
    lines: list[str] = []
    for event, payload in events:
        lines.append(f"event: {event}")
        lines.append(f"data: {json.dumps(payload)}")
        lines.append("")
    return lines


class _FakeResponse:
    """Minimal stand-in for ``requests.Response`` covering the subset used
    by ``collect_text_translation``/``translate_one``."""

    def __init__(self, lines: list[str], status_code: int = 200, text: str = ""):
        self._lines = lines
        self.status_code = status_code
        self.text = text

    def iter_lines(self, decode_unicode: bool = True):
        return iter(self._lines)


class _FakeByteResponse:
    """Stand-in for ``requests.Response`` that decodes its raw bytes using
    whatever ``self.encoding`` is set to at call time, matching real
    ``requests`` behavior where ``iter_lines(decode_unicode=True)`` decodes
    using ``response.encoding``. Used to prove ``collect_text_translation``
    forces UTF-8 decoding regardless of the charset `requests` would
    otherwise guess (ISO-8859-1 for `text/*` content types with no explicit
    `charset=`)."""

    def __init__(self, raw_lines: list[str], status_code: int = 200, text: str = ""):
        self._raw_lines = [line.encode("utf-8") for line in raw_lines]
        self.status_code = status_code
        self.text = text
        self.encoding = "ISO-8859-1"  # requests' default fallback for text/* with no charset.

    def iter_lines(self, decode_unicode: bool = True):
        encoding = self.encoding if decode_unicode else None
        for raw in self._raw_lines:
            yield raw.decode(encoding) if encoding else raw


# --- parse_sse_stream ---------------------------------------------------------

def test_parse_sse_stream_yields_all_event_types():
    lines = _sse_lines([
        ("token", {"pageNumber": 1, "token": "Hello"}),
        ("page", {"pageNumber": 1, "text": "Hello world"}),
        ("complete", {"totalPages": 1}),
    ])
    assert list(parse_sse_stream(lines)) == [
        ("token", {"pageNumber": 1, "token": "Hello"}),
        ("page", {"pageNumber": 1, "text": "Hello world"}),
        ("complete", {"totalPages": 1}),
    ]


def test_parse_sse_stream_skips_malformed_data_without_raising():
    lines = ["event: page", "data: not-json", "", "event: complete", "data: {\"totalPages\": 1}", ""]
    assert list(parse_sse_stream(lines)) == [("complete", {"totalPages": 1})]


# --- collect_text_translation: blank page / no-text regressions --------------

@pytest.mark.parametrize("strategy", ["single", "dual"])
def test_blank_page_text_is_empty_for_both_strategies(strategy: str):
    # The client-side parsing/collection behavior does not depend on
    # strategy; this asserts the invariant holds for the payload shape the
    # server would return under either strategy.
    lines = _sse_lines([
        ("page", {"pageNumber": 1, "text": ""}),
        ("complete", {"totalPages": 1}),
    ])
    pages_text, total_pages = collect_text_translation(_FakeResponse(lines))
    assert total_pages == 1
    assert pages_text[1] == ""


def test_no_error_event_for_blank_page_does_not_raise():
    lines = _sse_lines([
        ("page", {"pageNumber": 1, "text": ""}),
        ("complete", {"totalPages": 1}),
    ])
    # Must not raise TranslationStreamError.
    collect_text_translation(_FakeResponse(lines))


def test_token_concatenation_equals_page_text_and_no_marker_leak():
    events = [
        ("token", {"pageNumber": 1, "token": ""}),
        ("page", {"pageNumber": 1, "text": ""}),
        ("complete", {"totalPages": 1}),
    ]
    lines = _sse_lines(events)
    raw_tokens: list[str] = []
    page_text = None
    for event, payload in parse_sse_stream(lines):
        if event == "token":
            raw_tokens.append(payload["token"])
        elif event == "page":
            page_text = payload["text"]
    concatenated = "".join(raw_tokens)
    assert concatenated == page_text == ""
    assert "NO_TEXT_FOUND" not in concatenated
    assert all("NO_TEXT_FOUND" not in chunk for chunk in raw_tokens)


def test_mixed_page_document_blank_and_real_page_sequential_numbers():
    events = [
        ("page", {"pageNumber": 1, "text": ""}),
        ("token", {"pageNumber": 2, "token": "Bonjour"}),
        ("token", {"pageNumber": 2, "token": " le monde"}),
        ("page", {"pageNumber": 2, "text": "Bonjour le monde"}),
        ("complete", {"totalPages": 2}),
    ]
    pages_text, total_pages = collect_text_translation(_FakeResponse(_sse_lines(events)))
    assert total_pages == 2
    assert pages_text[1] == ""
    assert pages_text[2] == "Bonjour le monde"


def test_collect_text_translation_forces_utf8_decoding():
    # Regression test: `requests` would otherwise decode this UTF-8 stream as
    # ISO-8859-1 (its default for `text/*` responses with no `charset=`),
    # producing mojibake like "Ã©" instead of "é".
    events = [
        ("page", {"pageNumber": 1, "text": "Café, représentant âgée, œil"}),
        ("complete", {"totalPages": 1}),
    ]
    response = _FakeByteResponse(_sse_lines(events))
    pages_text, total_pages = collect_text_translation(response)
    assert total_pages == 1
    assert pages_text[1] == "Café, représentant âgée, œil"
    assert response.encoding == "utf-8"


def test_error_event_raises_translation_stream_error():
    lines = _sse_lines([("error", {"message": "boom"})])
    with pytest.raises(TranslationStreamError, match="boom"):
        collect_text_translation(_FakeResponse(lines))


def test_stream_without_complete_event_raises():
    lines = _sse_lines([("page", {"pageNumber": 1, "text": "hi"})])
    with pytest.raises(TranslationStreamError, match="complete"):
        collect_text_translation(_FakeResponse(lines))


# --- build_markdown_from_pages / evaluation.py compatibility ------------------

def test_build_markdown_round_trips_through_split_markdown_pages(tmp_path):
    pages_text = {1: "", 2: "Bonjour le monde"}
    markdown = build_markdown_from_pages(pages_text, 2)
    md_path = tmp_path / "out.md"
    md_path.write_text(markdown, encoding="utf-8")

    pages = split_markdown_pages(md_path, max_chars=0)
    assert [p[0] for p in pages] == [1, 2]
    assert pages[0][1] == ""
    assert pages[1][1] == "Bonjour le monde"


# --- translate_one end-to-end (TEXT branch) -----------------------------------

def _make_source(tmp_path) -> Path:
    source = tmp_path / "input.png"
    source.write_bytes(b"\x89PNG\r\n")
    return source


def test_translate_one_text_writes_tagged_markdown_file(tmp_path):
    source = _make_source(tmp_path)
    events = [
        ("page", {"pageNumber": 1, "text": ""}),
        ("page", {"pageNumber": 2, "text": "Bonjour le monde"}),
        ("complete", {"totalPages": 2}),
    ]
    session = MagicMock()
    session.post.return_value = _FakeResponse(_sse_lines(events))

    output_dir = tmp_path / "out"
    output_dir.mkdir()

    result = translate_one(
        session,
        source,
        url="http://localhost:8080/zia-trad/api/translation",
        target_language="fr",
        output_format=OutputFormat.TEXT,
        strategy="dual",
        run_date="20261222_000000",
        output=output_dir,
        request_timeout=5.0,
        poll_timeout=5.0,
        poll_initial_interval=0.1,
        poll_max_interval=0.1,
        poll_backoff_factor=2.0,
    )

    assert result.ok
    assert result.output is not None
    assert "_fmt-text_" in result.output.name
    assert result.output.suffix == ".md"

    pages = split_markdown_pages(result.output, max_chars=0)
    assert [p[0] for p in pages] == [1, 2]
    assert pages[0][1] == ""
    assert pages[1][1] == "Bonjour le monde"

    # Single synchronous POST; no job-polling GETs happen for the /text branch.
    session.post.assert_called_once()
    assert session.get.call_count == 0


def test_translate_one_text_error_event_marks_result_failed(tmp_path):
    source = _make_source(tmp_path)
    session = MagicMock()
    session.post.return_value = _FakeResponse(_sse_lines([("error", {"message": "token cap exceeded"})]))

    result = translate_one(
        session,
        source,
        url="http://localhost:8080/zia-trad/api/translation",
        target_language="fr",
        output_format=OutputFormat.TEXT,
        strategy="single",
        run_date="20261222_000000",
        output=tmp_path,
        request_timeout=5.0,
        poll_timeout=5.0,
        poll_initial_interval=0.1,
        poll_max_interval=0.1,
        poll_backoff_factor=2.0,
    )

    assert not result.ok
    assert "token cap exceeded" in result.detail
    assert result.output is None
