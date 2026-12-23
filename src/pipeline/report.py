#!/usr/bin/env python3
"""Aggregate evaluation JSON files into a Markdown + HTML MQM report.

Each JSON file (a list of ``ParsedPageReport`` written by ``evaluation.py``)
becomes one document row. Penalties and words are summed over all pages
before scoring::

    score = max(0, 100 - sum(penalty) / sum(words) * 1000)     PASS if >= 75

Usage::

    uv run src/pipeline/report.py data/evaluations --output-dir data/reports
    uv run src/pipeline/report.py a.json b.json --output-dir data/reports
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Optional, Sequence

import bleach
import markdown as md
from pydantic import TypeAdapter, ValidationError

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.pipeline.common import DATE_FORMAT, configure_logging, parse_output_name
from src.pipeline.schemas import ParsedPageReport, Severity, TranslationError

# MQM severity -> penalty weight (WMT / GEMBA-MQM standard weights).
SEVERITY_WEIGHTS: dict[Severity, int] = {
    Severity.MINOR: 1,
    Severity.MAJOR: 5,
    Severity.CRITICAL: 25,
}

# A document passes the quality gate when its normalized score meets this bar.
QUALITY_GATE_THRESHOLD = 75.0

logger = logging.getLogger("zia-report")

# ─────────────────────────────────────────────────────────────────────────────
# STATIC CONTENT — MQM ERROR CATEGORY REFERENCE
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_REFERENCE_MD = """\
- **ACC — Accuracy**
  - `MISTRANSLATION`: Translated text conveys a different meaning.
  - `OMISSION`: Source content is missing in the translation.
  - `ADDITION`: Content is added that has no basis in the source.
  - `UNTRANSLATED`: Source text left in the original language.
- **FLU — Fluency & Style**
  - `GRAMMAR`: Unnatural phrasing, syntactic errors, or grammatical mistakes.
  - `TERMINOLOGY`: Incorrect domain vocabulary or failure to maintain tone.
- **FOR — Formatting & Structure (Markdown)**
  - `STRUCTURE_LOSS`: Headings, lists, tables, or emphasis are not preserved.
  - `SEGMENTATION`: Paragraphs or sections are wrongly merged, split, or reordered.
- **COM — Completeness**
  - `HALLUCINATION`: Content in the translation that does not exist in the source.

| Severity | Weight | Meaning                                                                    |
|----------|--------|----------------------------------------------------------------------------|
| MINOR    | 1      | Blemish; does not affect comprehension.                                    |
| MAJOR    | 5      | Misrepresents source meaning or disrupts reading flow.                     |
| CRITICAL | 25     | Dangerous misinformation, complete meaning reversal, or unreadable output. |

**Sample Reliability** — how much a document's word count can be trusted to
produce a stable, representative MQM score:

| Reliability | Total Words     | Meaning                                                        |
|-------------|------------------|---------------------------------------------------------------|
| VERY_LOW    | < 200            | Sample too small; a single error can swing the score sharply. |
| LOW         | 200 – 999        | Small sample; score should be interpreted with caution.       |
| MEDIUM      | 1,000 – 4,999    | Reasonable sample size for a fairly stable score.             |
| HIGH        | ≥ 5,000          | Large sample; score is statistically robust.                  |

"""

GLOBAL_SUMMARY_HEADERS: list[str] = [
    "File Name",
    "Strategy",
    "Pages",
    "Doc MQM Score",
    "Sample Reliability",
    "QA",
    "Total Penalty",
    "Total Words",
    "Total Min. Err.",
    "Total Maj. Err.",
    "Total Crit. Err.",
]

ERROR_TABLE_HEADERS: list[str] = [
    "Page",
    "Segment",
    "Dimension",
    "Type",
    "Source Excerpt",
    "Target Excerpt",
    "Justification",
]


# ─────────────────────────────────────────────────────────────────────────────
# DATA MODELS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ErrorRecord:
    """One MQM error with the page/segment it was found in."""
    page: int
    segment_id: str
    error: TranslationError


@dataclass
class ReportEntry:
    """One aggregated, document-level report (one row of the global table)."""
    name: str
    strategy: str
    pages_evaluated: int
    total_words: int
    total_penalty: int
    minor_count: int
    major_count: int
    critical_count: int
    final_score: Optional[float]  # None when UNSCORABLE
    quality_gate: str  # PASS / FAIL / UNSCORABLE
    normalized_penalty: Optional[float]
    errors: list[ErrorRecord] = field(default_factory=list)
    judge_model: str = "unknown"
    prompt_hash: str = "unknown"
    temperature: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# MQM SCORING
# ─────────────────────────────────────────────────────────────────────────────

def compute_document_mqm_score(
    total_penalty: int, total_words: int
) -> tuple[Optional[float], str, Optional[float]]:
    """Return ``(final_score, quality_gate, normalized_penalty)``.

    With no words, a penalty-free document (e.g. a blank page correctly
    left empty) is a trivial 100/PASS; any penalty is UNSCORABLE because
    there is nothing to normalize against.
    """
    if total_words <= 0:
        if total_penalty <= 0:
            return 100.0, "PASS", 0.0
        return None, "UNSCORABLE", None

    normalized_penalty = total_penalty / total_words * 1000
    final_score = max(0.0, 100.0 - normalized_penalty)
    quality_gate = "PASS" if final_score >= QUALITY_GATE_THRESHOLD else "FAIL"
    return round(final_score, 2), quality_gate, round(normalized_penalty, 2)


def compute_sample_reliability(total_words: int) -> str:
    """Classify how stable the score is given the sample size."""
    if total_words < 200:
        return "VERY_LOW"
    if total_words < 1000:
        return "LOW"
    if total_words < 5000:
        return "MEDIUM"
    return "HIGH"


# ─────────────────────────────────────────────────────────────────────────────
# LOADING & AGGREGATION
# ─────────────────────────────────────────────────────────────────────────────

_PAGES = TypeAdapter(list[ParsedPageReport])
_STRATEGY_LABELS = {"dual": "Dual", "single": "Single"}


def load_evaluations(paths: Sequence[Path]) -> list[tuple[str, list[ParsedPageReport]]]:
    """Load and validate evaluation JSON files as ``(file_name, pages)``.

    Directories are expanded to their ``*.json`` files. A file that cannot
    be read, fails schema validation, or has no pages is skipped with a
    warning, so one bad file never aborts the run and a partially valid
    document is never scored as if it were complete.
    """
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.glob("*.json")) if path.is_dir() else [path])

    loaded: list[tuple[str, list[ParsedPageReport]]] = []
    for path in files:
        try:
            pages = _PAGES.validate_json(path.read_bytes())
        except (OSError, ValidationError) as exc:
            logger.warning("Skipping %s: %s", path, exc)
            continue
        if not pages:
            logger.warning("Skipping %s: no pages", path)
            continue
        loaded.append((path.name, pages))
    return loaded


def build_report_entries(
    loaded: Sequence[tuple[str, list[ParsedPageReport]]],
) -> list[ReportEntry]:
    """Aggregate each document's pages into one scored ``ReportEntry``.

    Severity counts and penalties are recomputed from the listed errors,
    never taken from the judge.
    """
    entries: list[ReportEntry] = []
    for name, pages in loaded:
        errors = [
            ErrorRecord(page.page, segment.segment_id, error)
            for page in pages
            for segment in page.segments
            for error in segment.errors
        ]
        counts = {severity: 0 for severity in Severity}
        for record in errors:
            counts[record.error.severity] += 1
        total_penalty = sum(SEVERITY_WEIGHTS[s] * n for s, n in counts.items())
        total_words = sum(page.metadata.translation_word_count for page in pages)
        final_score, quality_gate, normalized_penalty = compute_document_mqm_score(
            total_penalty, total_words
        )
        parsed = parse_output_name(name)
        metadata = pages[0].metadata

        entries.append(ReportEntry(
            name=name,
            strategy=_STRATEGY_LABELS.get(parsed.strategy.lower(), "Unknown") if parsed else "Unknown",
            pages_evaluated=len(pages),
            total_words=total_words,
            total_penalty=total_penalty,
            minor_count=counts[Severity.MINOR],
            major_count=counts[Severity.MAJOR],
            critical_count=counts[Severity.CRITICAL],
            final_score=final_score,
            quality_gate=quality_gate,
            normalized_penalty=normalized_penalty,
            errors=errors,
            judge_model=metadata.judge_model,
            prompt_hash=metadata.prompt_hash,
            temperature=metadata.temperature,
        ))
    return entries


# ─────────────────────────────────────────────────────────────────────────────
# MARKDOWN RENDERING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _bold(value: Any) -> str:
    """Wrap *value* in Markdown bold markers."""
    return f"**{value}**"


# Backslash-escape Markdown link/image delimiters (and the backslash itself,
# so an existing one can't cancel an escape) plus the table cell separator.
_MD_CELL_ESCAPES = str.maketrans({c: "\\" + c for c in "\\[]()!|"})


def _escape_cell(value: Any) -> str:
    """Make a value safe for a Markdown table cell.

    Excerpts and judge output are untrusted. Raw HTML is HTML-escaped
    (Markdown passes it through and the Bleach allowlist would keep tags
    like ``<b>``/``<table>``), and Markdown link/image syntax is
    backslash-escaped so ``![x](url)`` stays literal text in both the .md
    and .html reports.
    """
    text = "" if value is None else escape(str(value).translate(_MD_CELL_ESCAPES))
    text = text.replace("\n", " ").replace("\r", " ")
    return text.strip()


def _make_md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Render a GitHub-flavored Markdown table from headers and row values."""
    if not rows:
        return "*No data available.*\n"

    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(_escape_cell(v) for v in row) + " |" for row in rows
    ]
    return "\n".join([header_line, separator_line, *body_lines]) + "\n"


def _render_run_metadata_line(entries: list[ReportEntry]) -> str:
    """Build the ``Judge model · Prompt hash · Temperature`` line; distinct
    values across reports are joined with ``/`` so drift stays visible."""
    def _unique_values(values: list[Any]) -> str:
        unique = sorted({str(v) for v in values if v is not None and str(v) != ""})
        return " / ".join(_escape_cell(v) for v in unique) if unique else "—"

    judge_model = _unique_values([e.judge_model for e in entries])
    prompt_hash = _unique_values([e.prompt_hash for e in entries])
    temperature = _unique_values([e.temperature for e in entries])

    return (
        f"**Judge model:** {judge_model}  ·  "
        f"**Prompt hash:** {prompt_hash}  ·  "
        f"**Temperature:** {temperature}"
    )


_GATE_DISPLAY = {"PASS": "✅ PASS", "FAIL": "❌ FAIL", "UNSCORABLE": "⚠️ UNSCORABLE"}


def _score_display(entry: ReportEntry) -> str:
    return "N/A" if entry.final_score is None else f"{entry.final_score:.2f}"


def render_global_summary_table(entries: list[ReportEntry]) -> str:
    """Build Section 1's global summary table, including the bold footer row."""
    if not entries:
        return "*No reports were successfully processed.*\n"

    rows: list[list[Any]] = []
    for entry in entries:
        rows.append([
            entry.name[:30],  # Truncated to keep the summary table readable.
            entry.strategy,
            entry.pages_evaluated,
            _score_display(entry),
            compute_sample_reliability(entry.total_words),
            _GATE_DISPLAY[entry.quality_gate],
            entry.total_penalty,
            entry.total_words,
            entry.minor_count,
            entry.major_count,
            entry.critical_count,
        ])

    # Footer: mean score over scorable entries; every count column summed.
    scorable_scores = [e.final_score for e in entries if e.final_score is not None]
    mean_score_display = f"{statistics.fmean(scorable_scores):.2f}" if scorable_scores else "N/A"
    total_words_all = sum(e.total_words for e in entries)
    rows.append([
        _bold("TOTAL / AVERAGE"),
        _bold("—"),
        _bold(sum(e.pages_evaluated for e in entries)),
        _bold(mean_score_display),
        _bold(compute_sample_reliability(total_words_all)),
        _bold("—"),
        _bold(sum(e.total_penalty for e in entries)),
        _bold(total_words_all),
        _bold(sum(e.minor_count for e in entries)),
        _bold(sum(e.major_count for e in entries)),
        _bold(sum(e.critical_count for e in entries)),
    ])

    return _make_md_table(GLOBAL_SUMMARY_HEADERS, rows)


def _errors_table_for_severity(errors: list[ErrorRecord], severity: Severity) -> str:
    """Render the error table for a single severity level."""
    rows = [
        [
            r.page,
            r.segment_id,
            r.error.dimension.value,
            r.error.type.value,
            r.error.location.source_substring,
            r.error.location.target_substring,
            r.error.justification,
        ]
        for r in errors
        if r.error.severity == severity
    ]
    if not rows:
        return f"*No {severity.value.lower()} errors detected.*\n"
    return _make_md_table(ERROR_TABLE_HEADERS, rows)


def render_report_section(entry: ReportEntry) -> str:
    """Build the full Section-2 breakdown for a single report."""
    if entry.final_score is not None and entry.total_words > 0:
        calculation = [
            "```",
            "normalized_penalty = (total_penalty / total_words) * 1000",
            f"                   = ({entry.total_penalty} / {entry.total_words}) * 1000",
            f"                   = {entry.normalized_penalty}",
            "",
            "final_score = max(0.0, 100.0 - normalized_penalty)",
            f"            = max(0.0, 100.0 - {entry.normalized_penalty})",
            f"            = {entry.final_score:.2f}",
            "```",
        ]
    elif entry.final_score is None:
        calculation = ["MQM score unavailable: penalties were recorded but there are no words to normalize against."]
    else:
        calculation = ["No words and no penalties: score is 100 (PASS)."]

    lines = [
        f"## 📄 {_escape_cell(entry.name)}",
        "",
        f"**Strategy:** {entry.strategy}  ",
        f"**Document MQM Score:** {_score_display(entry)}  |  "
        f"**Quality Gate:** {_GATE_DISPLAY[entry.quality_gate]}  ",
        f"**Pages Evaluated:** {entry.pages_evaluated}  |  "
        f"**Total Penalty:** {entry.total_penalty}  |  "
        f"**Total Words:** {entry.total_words}",
        "",
        "<details>",
        "<summary>MQM Score Calculation</summary>",
        "",
        *calculation,
        "",
        "</details>",
        "",
        "",
        f"#### 🟡 Minor Errors ({entry.minor_count})",
        "",
        _errors_table_for_severity(entry.errors, Severity.MINOR),
        f"#### 🟠 Major Errors ({entry.major_count})",
        "",
        _errors_table_for_severity(entry.errors, Severity.MAJOR),
        f"#### 🔴 Critical Errors ({entry.critical_count})",
        "",
        _errors_table_for_severity(entry.errors, Severity.CRITICAL),
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# HTML OUTPUT
# ─────────────────────────────────────────────────────────────────────────────

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{
    font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    max-width: 1200px;
    margin: 2rem auto;
    padding: 0 1.5rem;
    line-height: 1.6;
    color: #1f2328;
  }}
  h1, h2, h3, h4 {{ border-bottom: 1px solid #d0d7de; padding-bottom: .3em; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1em 0; display: block; overflow-x: auto; }}
  th, td {{ border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; }}
  th {{ background-color: #f6f8fa; }}
  tr:nth-child(even) {{ background-color: #f6f8fa; }}
  code {{ background-color: #f6f8fa; padding: .2em .4em; border-radius: 6px; }}
  pre {{ background-color: #f6f8fa; padding: 1em; border-radius: 6px; overflow-x: auto; }}
  details {{ margin: .5em 0; }}
  hr {{ border: none; border-top: 1px solid #d0d7de; margin: 2em 0; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


# Allowlist for the Markdown-converted HTML body: only the tags/attributes
# the report's own formatting needs; scripts, event handlers, iframes,
# forms, etc. are stripped.
_ALLOWED_TAGS = [
    "p", "br", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "strong", "b", "em", "i", "u", "s", "del",
    "ul", "ol", "li",
    "table", "thead", "tbody", "tr", "th", "td",
    "code", "pre", "blockquote",
    "details", "summary",
    "a",
]
_ALLOWED_ATTRIBUTES = {
    "a": ["href", "title"],
    "th": ["align"],
    "td": ["align"],
}
# Only allow http(s)/mailto links — blocks `javascript:`/`data:` URL schemes.
_ALLOWED_PROTOCOLS = ["http", "https", "mailto"]


def _sanitize_html(html_fragment: str) -> str:
    """Strip any tag/attribute/URL scheme not on the report's allowlist."""
    return bleach.clean(
        html_fragment,
        tags=_ALLOWED_TAGS,
        attributes=_ALLOWED_ATTRIBUTES,
        protocols=_ALLOWED_PROTOCOLS,
        strip=True,
    )


def markdown_to_html(markdown_text: str, title: str = "Report") -> str:
    """Convert a Markdown string into a fully self-contained HTML document."""
    body = md.markdown(
        markdown_text,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    body = _sanitize_html(body)
    # The title is not sanitized by bleach, so escape it explicitly.
    return _HTML_TEMPLATE.format(title=escape(title), body=body)


# ─────────────────────────────────────────────────────────────────────────────
# TOP-LEVEL ORCHESTRATION
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_TITLE = "Translation Evaluation — Markdown Summary Report"


def generate_markdown_report(entries: list[ReportEntry], title: str = DEFAULT_TITLE) -> str:
    """Render the complete Markdown report for ``entries``."""
    total_pages = sum(entry.pages_evaluated for entry in entries)
    total_errors = sum(len(entry.errors) for entry in entries)
    generated_at = datetime.now().strftime("%B %d, %Y at %H:%M")

    parts: list[str] = [
        f"# {title}",
        "",
        f"*Generated on {generated_at}*  ·  *{len(entries)} report(s) processed*  ·  "
        f"*{total_pages} page(s) evaluated*  ·  *{total_errors} error(s) recorded*",
        "",
        _render_run_metadata_line(entries),
        "",
        "---",
        "",
        "## 1. Global Summary",
        "",
        render_global_summary_table(entries),
        "---",
        "<br>",
        "",
        "## 2. Detailed Per-Report Breakdown",
        "",
        "### MQM Error Category Reference",
        "",
        CATEGORY_REFERENCE_MD,
        "",
        "<br>",
        "",
    ]
    if entries:
        parts.append("\n\n---\n\n".join(render_report_section(entry) for entry in entries))
    else:
        parts.append("*No valid reports to display.*")
    return "\n".join(parts).rstrip() + "\n"


def write_report(entries: list[ReportEntry], md_path: Path, title: str = DEFAULT_TITLE) -> Path:
    """Write the Markdown report to ``md_path`` and its HTML rendering next
    to it; return the HTML path."""
    markdown = generate_markdown_report(entries, title=title)
    html_path = md_path.with_suffix(".html")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(markdown_to_html(markdown, title=title), encoding="utf-8")
    logger.info("Report written -> %s and %s", md_path, html_path)
    return html_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a Markdown + HTML summary report from evaluation JSON "
            "files and/or directories containing them."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Evaluation JSON files and/or directories of them.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help=(
            "Directory to write auto-named 'report_YYYYMMDD_HHMMSS.md' and "
            "'report_YYYYMMDD_HHMMSS.html' files into."
        ),
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    entries = build_report_entries(load_evaluations(args.paths))
    if not entries:
        logger.error(
            "No valid evaluation reports found in: %s", ", ".join(map(str, args.paths))
        )
        return 1

    md_path = args.output_dir / f"report_{datetime.now().strftime(DATE_FORMAT)}.md"
    html_path = write_report(entries, md_path)

    print(
        f"\n{'='*60}\n"
        f"  ✅  Markdown report ready: {md_path}\n"
        f"  ✅  HTML report ready: {html_path}\n"
        f"{'='*60}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
