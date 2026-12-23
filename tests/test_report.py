import json

from src.pipeline.report import (
    build_report_entries,
    generate_markdown_report,
    load_evaluations,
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

    loaded = load_evaluations([tmp_path])

    assert [name for name, _ in loaded] == ["good_target-fr_dual_x.json"]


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
