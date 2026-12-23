import json

import pytest

from src.pipeline.report import (
    build_report_entries,
    generate_markdown_report,
    load_evaluations,
    markdown_to_html,
)


def _error(error_id, severity):
    return {
        "error_id": error_id,
        "evidence": "src vs tgt",
        "justification": "Meaning changed.",
        "dimension": "ACC",
        "type": "MISTRANSLATION",
        "severity": severity,
        "location": {"source_substring": "a", "target_substring": "<b>b</b>"},
        "root_cause": "TRANSLATION_MODEL",
    }


def _page(page, words, severities):
    return {
        "document_id": f"doc_p{page}",
        "page": page,
        "segments": [{
            "segment_id": "paragraph_1",
            "comparison": {"original": "a", "final_translation": "b"},
            "errors": [_error(f"E{i:02d}", s) for i, s in enumerate(severities, 1)],
        }],
        "summary": {
            "translation_quality": "HIGH",
            "formatting_quality": "HIGH",
            "pipeline_assessment": "Fine.",
            "overall_risk": "LOW",
        },
        "metadata": {
            "source_language": "sr",
            "target_language": "fr",
            "translation_word_count": words,
            "judge_model": "judge",
            "prompt_hash": "abc123",
            "temperature": 0.0,
        },
    }


def _write(path, pages):
    path.write_text(json.dumps(pages), encoding="utf-8")


def test_entries_aggregate_pages_and_detect_strategy(tmp_path):
    _write(
        tmp_path / "doc_target-fr_dual_20260101_000000_20260101_000100.json",
        [_page(1, 100, ["MINOR", "MAJOR"]), _page(2, 100, ["CRITICAL"])],
    )
    _write(
        tmp_path / "doc_target-fr_single_20260101_000000_20260101_000100.json",
        [_page(1, 1000, [])],
    )

    entries = build_report_entries(load_evaluations([tmp_path]))

    by_strategy = {e.strategy: e for e in entries}
    dual = by_strategy["Dual"]
    assert dual.pages_evaluated == 2
    assert dual.total_words == 200
    assert dual.total_penalty == 31
    assert (dual.minor_count, dual.major_count, dual.critical_count) == (1, 1, 1)
    assert dual.normalized_penalty == 155.0
    assert dual.final_score == 0.0
    assert dual.quality_gate == "FAIL"

    single = by_strategy["Single"]
    assert single.final_score == 100.0
    assert single.quality_gate == "PASS"


def test_invalid_files_are_skipped(tmp_path):
    _write(tmp_path / "good_target-fr_dual_x.json", [_page(1, 100, [])])
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    bad_page = _page(1, 100, [])
    del bad_page["metadata"]["judge_model"]
    _write(tmp_path / "missing_field.json", [bad_page])
    _write(tmp_path / "empty.json", [])
    null_segment = _page(1, 100, [])
    null_segment["segments"] = [None]
    _write(tmp_path / "null_segment.json", [null_segment])

    loaded = load_evaluations([tmp_path])

    assert [name for name, _ in loaded] == ["good_target-fr_dual_x.json"]


@pytest.mark.parametrize("words", [-1, 0.5, 1.0, True, "5", None])
def test_invalid_word_counts_are_rejected(tmp_path, words):
    _write(tmp_path / "doc.json", [_page(1, 100, []), _page(2, words, [])])

    assert load_evaluations([tmp_path]) == []


def test_zero_words_scoring(tmp_path):
    _write(tmp_path / "penalized.json", [_page(1, 0, ["MINOR"])])
    _write(tmp_path / "blank.json", [_page(1, 0, [])])

    entries = {e.name: e for e in build_report_entries(load_evaluations([tmp_path]))}

    assert entries["penalized.json"].final_score is None
    assert entries["penalized.json"].quality_gate == "UNSCORABLE"
    assert entries["penalized.json"].strategy == "Unknown"
    assert entries["blank.json"].final_score == 100.0
    assert entries["blank.json"].quality_gate == "PASS"


def test_markdown_escapes_untrusted_excerpts(tmp_path):
    _write(tmp_path / "doc_target-fr_dual_x.json", [_page(1, 100, ["MINOR"])])

    markdown = generate_markdown_report(build_report_entries(load_evaluations([tmp_path])))

    assert "&lt;b&gt;b&lt;/b&gt;" in markdown
    assert "<b>b</b>" not in markdown


def test_markdown_links_and_images_stay_literal(tmp_path):
    page = _page(1, 100, ["MINOR"])
    location = page["segments"][0]["errors"][0]["location"]
    location["source_substring"] = "![scan](https://example.test/track)"
    location["target_substring"] = "\\[click](https://example.test/x)"
    _write(tmp_path / "doc_target-fr_dual_x.json", [page])

    markdown = generate_markdown_report(build_report_entries(load_evaluations([tmp_path])))
    html = markdown_to_html(markdown)

    assert "\\!\\[scan\\]\\(https://example.test/track\\)" in markdown
    assert "\\\\\\[click\\]\\(https://example.test/x\\)" in markdown
    assert "<img" not in html
    assert "example.test" in html and 'href="https://example.test' not in html
    assert "![scan](https://example.test/track)" in html
    assert "\\[click](https://example.test/x)" in html


def test_filename_and_metadata_are_escaped(tmp_path):
    page = _page(1, 100, [])
    page["metadata"]["judge_model"] = "<script>x</script>"
    page["metadata"]["prompt_hash"] = "`<table>`"
    _write(tmp_path / "<table>.json", [page])

    markdown = generate_markdown_report(build_report_entries(load_evaluations([tmp_path])))
    html = markdown_to_html(markdown)

    assert "## 📄 &lt;table&gt;.json" in markdown
    assert html.count("<table>") == markdown_to_html(
        generate_markdown_report([])
    ).count("<table>") + 1  # only the summary table is added
    assert "<script>" not in html and "&lt;script&gt;" in html
