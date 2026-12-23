from pathlib import Path

from src.pipeline.common import OutputName, build_output_name, parse_output_name


def test_build_and_parse_output_name_round_trip():
    name = build_output_name(
        Path("doc.pdf"), "fr", "dual", "20260101_120000", ".md", format_tag="text"
    )
    assert name == "doc_target-fr_dual_fmt-text_20260101_120000.md"
    assert parse_output_name(name) == OutputName("doc", "fr", "dual")


def test_parse_output_name_uses_last_target_marker():
    name = build_output_name(
        Path("doc_target-de_single_20250101_000000.md"), "fr", "single", "20260101_120000", ".md"
    )
    assert parse_output_name(name) == OutputName(
        "doc_target-de_single_20250101_000000", "fr", "single"
    )


def test_parse_output_name_returns_none_for_unrelated_names():
    assert parse_output_name("notes.md") is None
    assert parse_output_name("doc_target-.md") is None
