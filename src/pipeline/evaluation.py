#!/usr/bin/env python3
"""LLM-as-a-judge evaluation of translated Markdown against the original.

For each original (PDF/PNG/JPEG) and each matching translated Markdown:

1. Render every original page to PNG (PyMuPDF) and measure its source word
   count (text layer, OCR-checked) -- the MQM denominator.
2. Split the Markdown on ``MD_PAGE_BREAK``; page counts must match.
3. Send each (page image, translated page) pair to an OpenAI-compatible
   vLLM endpoint, constrained to the ``LLMPageReport`` JSON schema.
4. Stamp pipeline metadata, drop errors whose quoted evidence is not in the
   translation, and write one JSON list per translation to ``--result-dir``.

``--original`` may be a file or a directory. ``--translated`` may be a
single ``.md`` file (only with a single original) or a directory, in which
case every Markdown whose name parses (``common.parse_output_name``) back to
the original's stem is evaluated.

Example::

    uv run src/pipeline/evaluation.py -O data/pdfs -T data/translations -r data/evaluations
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import fitz  # PyMuPDF
import httpx
from openai import OpenAI
from pydantic import ValidationError

from src.pipeline.common import (
    DATE_FORMAT,
    MD_PAGE_BREAK,
    configure_logging,
    discover_inputs,
    find_duplicate_stems,
    parse_output_name,
)
from src.pipeline.schemas import ErrorType, LLMPageReport, ParsedPageReport
from src.pipeline.word_count import count_plain_words, count_translation_words


# --- Defaults (overridable via environment / .env) --------------------------

LLM_JUDGE_URL = os.getenv("LLM_JUDGE_URL")
LLM_JUDGE_MODEL_NAME = os.getenv("LLM_JUDGE_MODEL_NAME")
CA_BUNDLE = os.getenv("CA_BUNDLE")
LLM_JUDGE_API_KEY = os.getenv("LLM_JUDGE_API_KEY")

LLM_JUDGE_PROMPT = Path(os.getenv("LLM_JUDGE_PROMPT", "prompts/evaluation_prompt.md"))
LLM_JUDGE_TEMPERATURE = float(os.getenv("LLM_JUDGE_TEMPERATURE", "0.0"))          # deterministic evaluation
LLM_JUDGE_MAX_TOKEN = int(os.getenv("LLM_JUDGE_MAX_TOKEN", "8192"))          # budget for dense pages (18+ segments, 13+ errors)
LLM_JUDGE_MAX_CHAR = int(os.getenv("LLM_JUDGE_MAX_CHAR", "24000"))          # per markdown page, to stay within context
LLM_JUDGE_RENDER_DPI = int(os.getenv("LLM_JUDGE_RENDER_DPI", "200"))           # 200 DPI is the sweet spot for VLM OCR quality
LLM_JUDGE_REQUEST_TIMEOUT = float(os.getenv("LLM_JUDGE_REQUEST_TIMEOUT", "300.0"))    # seconds to wait for the model response
LLM_JUDGE_FREQUENCY_PENALTY = float(os.getenv("LLM_JUDGE_FREQUENCY_PENALTY", "0"))    # set to 0 so far but can be tuned if needed
LLM_JUDGE_PRESENCE_PENALTY = float(os.getenv("LLM_JUDGE_PRESENCE_PENALTY", "0"))    # set to 0 so far but can be tuned if needed

logger = logging.getLogger("zia-evaluation")


# --- Prompt loader ----------------------------------------------------------

_MD_FENCE = re.compile(r"^```[a-zA-Z]*\n?(.*?)\n?```\s*$", re.DOTALL)


def load_prompt(path: Path) -> str:
    """Load a system prompt, stripping an optional wrapping code fence."""
    raw = path.read_text(encoding="utf-8").strip()
    m = _MD_FENCE.match(raw)
    if m:
        raw = m.group(1).strip()
    return raw


def compute_prompt_hash(prompt_text: str) -> str:
    """Return a short, stable hash of a prompt's content (drift detection)."""
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]


# --- Input helpers ----------------------------------------------------------

def find_matching_translations(original_stem: str, translated_dir: Path) -> list[Path]:
    """Return every ``.md`` in ``translated_dir`` generated from ``original_stem``.

    Matches on the parsed source stem rather than a prefix, so ``invoice``
    does not match translations of ``invoice_target-fr_copy.pdf``.
    """
    return sorted(
        p for p in translated_dir.glob("*.md")
        if p.is_file()
        and (parsed := parse_output_name(p.name)) is not None
        and parsed.stem == original_stem
    )


def split_markdown_pages(
    path: Path, *, max_chars: int
) -> list[tuple[int, str, int]]:
    """Split translated Markdown on ``MD_PAGE_BREAK`` (no divider = one page).

    Returns ``(page_num, text, translation_word_count)`` tuples (1-based).
    Raises ``ValueError`` if ``max_chars > 0`` and a page exceeds it: a
    truncated page would be scored against its full word count.
    """
    raw = path.read_text(encoding="utf-8")
    chunks = raw.split(MD_PAGE_BREAK)
    pages: list[tuple[int, str, int]] = []
    for index, chunk in enumerate(chunks, start=1):
        text = chunk.strip()
        word_count = count_translation_words(text)
        if max_chars > 0 and len(text) > max_chars:
            raise ValueError(
                f"Markdown page {index} of {path.name} has {len(text)} characters, "
                f"exceeding max_chars={max_chars}; refusing to score truncated text"
            )
        pages.append((index, text, word_count))
    return pages


def _ocr_fallback_word_count(page: "fitz.Page", *, dpi: int) -> Optional[int]:
    """Tesseract-OCR word count of the rendered page, or ``None`` if OCR
    is unavailable/failed (distinct from a measured ``0``).

    Keeps the MQM denominator strategy-independent for scanned pages; the
    translated Markdown's count would roughly double for "dual" output.
    """
    try:
        ocr_textpage = page.get_textpage_ocr(dpi=dpi, full=True)
        ocr_text = page.get_text(textpage=ocr_textpage)
    except Exception as exc:  # pragma: no cover - depends on Tesseract availability
        logger.warning(
            "OCR word-count fallback unavailable for page %d (%s); the MQM "
            "denominator will fall back to the translated Markdown's word "
            "count, which is not strategy-independent for 'dual' output.",
            page.number + 1, exc,
        )
        return None
    return count_plain_words(ocr_text)


def render_original_pages(path: Path, *, dpi: int) -> list[tuple[int, str, Optional[int]]]:
    """Render each page of a PDF/image to base64 PNG at ``dpi``.

    Returns ``(page_num, b64_png, source_word_count)`` tuples (1-based).
    ``source_word_count`` is the text-layer count, OCR-checked when the layer
    is empty or the page embeds an image (a scanned body behind a selectable
    page number would otherwise give a near-zero denominator); the larger of
    the two is kept. It is ``None`` when that OCR check was needed but
    failed, so the caller falls back to the translated page's count.
    """
    pages: list[tuple[int, str, Optional[int]]] = []
    with fitz.open(path) as doc:
        for index, page in enumerate(doc, start=1):
            matrix = fitz.Matrix(dpi / 72, dpi / 72)
            pixmap = page.get_pixmap(matrix=matrix)
            png_bytes = pixmap.tobytes("png")
            native_word_count = count_plain_words(page.get_text())
            has_embedded_image = bool(page.get_images(full=True))
            source_word_count: Optional[int] = native_word_count
            if native_word_count == 0 or has_embedded_image:
                ocr_word_count = _ocr_fallback_word_count(page, dpi=dpi)
                # If OCR fails, the unverified text layer may hold only a page
                # number, so the source count is treated as unavailable.
                source_word_count = (
                    None if ocr_word_count is None
                    else max(native_word_count, ocr_word_count)
                )
            b64 = base64.b64encode(png_bytes).decode("ascii")
            logger.debug(
                "Rendered page %d of %s at %d DPI (%d bytes PNG, %s source word(s))",
                index, path.name, dpi, len(png_bytes), source_word_count,
            )
            pages.append((index, b64, source_word_count))
    return pages


def build_user_message(
    page_image_b64: str, translated_text: str, expected_target_language: str
) -> list[dict]:
    """Build the multimodal user message: page image, then the expected
    target language and the translated page text."""
    return [
        {"type": "text", "text": "ORIGINAL_DOCUMENT (image of PDF page):"},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{page_image_b64}"},
        },
        {
            "type": "text",
            "text": (
                f"EXPECTED_TARGET_LANGUAGE: {expected_target_language}\n\n"
                f"TRANSLATED_DOCUMENT:\n{translated_text}"
            ),
        },
    ]


# --- JSON parsing & validation ----------------------------------------------

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def parse_and_validate_report(
    raw: str,
    *,
    page_num: int,
    doc_stem: str,
    expected_target_language: str,
    translation_word_count: int,
    judge_model: str,
    prompt_hash: str,
    temperature: float,
) -> Optional[ParsedPageReport]:
    """Parse raw model output into a ``ParsedPageReport``, or ``None``.

    Strips ``<think>`` blocks and a fence wrapping the whole response, then
    stamps the pipeline-owned fields (page identity, target language, word
    count, judge provenance) before validating. Truncated output is not
    repaired; the caller saves the raw text for inspection.
    """
    if not raw:
        return None
    text = _THINK_BLOCK.sub("", raw.strip()).strip()
    if not text:
        logger.debug("Model output contained only a thinking block and no JSON.")
        return None

    # Only unwrap a fence enclosing the *entire* response: JSON string values
    # may legitimately contain fenced Markdown.
    fenced = _JSON_FENCE.fullmatch(text)
    if fenced:
        text = fenced.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        logger.warning(
            "Page %d: model output is not a JSON object (%d chars). Raw file will be saved.",
            page_num, len(raw),
        )
        return None

    data["document_id"] = f"{doc_stem}_p{page_num}"
    data["page"] = page_num
    metadata = data.get("metadata")
    if not isinstance(metadata, dict):
        metadata = data["metadata"] = {}
    metadata.update(
        target_language=expected_target_language,
        translation_word_count=translation_word_count,
        judge_model=judge_model,
        prompt_hash=prompt_hash,
        temperature=temperature,
    )

    try:
        return ParsedPageReport.model_validate(data)
    except ValidationError as exc:
        logger.warning(
            "Page %d: JSON parsed but failed schema validation: %s",
            page_num,
            exc.errors()[0],
        )
        return None


def validate_error_evidence(
    report: ParsedPageReport, translated_text: str
) -> ParsedPageReport:
    """Drop errors whose ``target_substring`` is not a verbatim quote from
    ``translated_text``: the judge may assess, but not invent evidence.

    ``OMISSION`` errors with an empty ``target_substring`` are exempt; any
    other error with empty or unlocatable evidence is dropped and logged.
    """
    for segment in report.segments:
        kept: list = []
        for error in segment.errors:
            target_substring = error.location.target_substring
            if error.type == ErrorType.OMISSION and not target_substring:
                kept.append(error)
                continue
            if target_substring and target_substring in translated_text:
                kept.append(error)
            else:
                logger.warning(
                    "Page %d, segment %r, error %s: dropping error with "
                    "fabricated evidence; target_substring %r was not found "
                    "in the translated document.",
                    report.page, segment.segment_id, error.error_id, target_substring,
                )
        segment.errors = kept
    return report


# --- Model call -------------------------------------------------------------

def request_evaluation(
    client: OpenAI,
    *,
    page_image_b64: str,
    translated_text: str,
    expected_target_language: str,
    system_prompt: str,
    model_name: str,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool,
    frequency_penalty: float,
    presence_penalty: float,
) -> str:
    """Call the chat-completions endpoint and return the raw text content."""
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": build_user_message(
                    page_image_b64, translated_text, expected_target_language
                ),
            },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        # Non-zero values can break degenerate repetition loops that would
        # otherwise exhaust max_tokens and truncate the JSON.
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "LLMPageReport",
                "schema": LLMPageReport.model_json_schema(),
                "strict": True,
            },
        },
        extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
    )
    return completion.choices[0].message.content or ""


# --- Report output ----------------------------------------------------------

def write_raw_failure(
    raw: str,
    result_dir: Path,
    translated: Path,
    run_date: str,
    page_num: int,
) -> Path:
    """Persist the raw model output for a page that failed JSON parsing."""
    result_dir.mkdir(parents=True, exist_ok=True)
    out = result_dir / f"{translated.stem}_p{page_num}_{run_date}.raw.txt"
    out.write_text(raw, encoding="utf-8")
    logger.error("Model output was not valid JSON; wrote raw output -> %s", out)
    return out


# --- Core pipeline ----------------------------------------------------------

def evaluate_pair(
    client: OpenAI,
    *,
    original: Path,
    original_pages: list[tuple[int, str, Optional[int]]],
    translated_md: Path,
    system_prompt: str,
    run_date: str,
    args: argparse.Namespace,
) -> int:
    """Evaluate one (original, translation) pair and write its JSON report.

    Returns 0 on success, 1 if any page failed (no report written), or 2 on
    a fatal input error (unreadable Markdown, bad filename, page mismatch).
    """
    parsed_name = parse_output_name(translated_md.name)
    if parsed_name is None:
        logger.error(
            "Cannot parse target language from %s (expected "
            "'<stem>_target-<language>_<strategy>_...')", translated_md.name,
        )
        return 2
    expected_target_language = parsed_name.language

    try:
        translated_pages = split_markdown_pages(translated_md, max_chars=args.max_chars)
    except (OSError, ValueError) as exc:
        logger.error("Failed to read translated markdown %s: %s", translated_md, exc)
        return 2

    if len(original_pages) != len(translated_pages):
        logger.error(
            "Page count mismatch for %s vs %s: original has %d page(s), translated has %d.",
            original.name, translated_md.name, len(original_pages), len(translated_pages),
        )
        return 2

    logger.info(
        "Original=%s, Translated=%s (%d page(s)); model=%s",
        original.name, translated_md.name, len(original_pages), args.model,
    )

    page_reports: list[ParsedPageReport] = []
    failed_pages: list[int] = []
    prompt_hash = compute_prompt_hash(system_prompt)

    for (page_num, orig_b64, source_word_count), (_, trans_text, trans_word_count) in zip(
        original_pages, translated_pages
    ):
        logger.info("Evaluating page %d / %d …", page_num, len(original_pages))

        # The source count is strategy-independent ("dual" output roughly
        # doubles the translated count); fall back only if it was unmeasurable.
        word_count = source_word_count if source_word_count is not None else trans_word_count

        report = None
        raw = ""
        try:
            raw = request_evaluation(
                client,
                page_image_b64=orig_b64,
                translated_text=trans_text,
                expected_target_language=expected_target_language,
                system_prompt=system_prompt,
                model_name=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                enable_thinking=args.enable_thinking,
                frequency_penalty=args.frequency_penalty,
                presence_penalty=args.presence_penalty,
            )
        except Exception as exc:  # pragma: no cover - network/endpoint dependent
            logger.error("Evaluation request failed for page %d: %s", page_num, exc)

        if raw:
            report = parse_and_validate_report(
                raw,
                page_num=page_num,
                doc_stem=original.stem,
                expected_target_language=expected_target_language,
                translation_word_count=word_count,
                judge_model=args.model,
                prompt_hash=prompt_hash,
                temperature=args.temperature,
            )

        if report is None:
            write_raw_failure(raw, args.result_dir, translated_md, run_date, page_num)
            failed_pages.append(page_num)
            continue

        page_reports.append(validate_error_evidence(report, trans_text))

    if failed_pages:
        logger.error(
            "Incomplete evaluation for %s; withholding scoreable JSON (failed pages: %s).",
            translated_md.name, ", ".join(str(p) for p in failed_pages),
        )
        return 1

    out = args.result_dir / f"{translated_md.stem}_{run_date}.json"
    args.result_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([r.model_dump(mode="json") for r in page_reports], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote report (%d page(s)) -> %s", len(page_reports), out)
    return 0


def openai_base_url(url: str) -> str:
    """Return ``url`` ending in exactly one ``/v1`` (accepts it with or without)."""
    url = url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


def run(args: argparse.Namespace) -> int:
    """Evaluate every original against its matching translation(s).

    Returns 0 if everything succeeded, 2 if nothing could be evaluated,
    otherwise the worst per-pair return code.
    """
    originals = discover_inputs(args.original)
    if not originals:
        logger.error("No PDF/PNG/JPEG original found at %s", args.original)
        return 2
    if not args.translated.exists():
        logger.error("Translated path does not exist: %s", args.translated)
        return 2
    translated_is_file = args.translated.is_file()
    if translated_is_file and (args.original.is_dir() or args.translated.suffix.lower() != ".md"):
        logger.error(
            "--translated must be a directory, or a single .md file when "
            "--original is a single file (got: %s)", args.translated,
        )
        return 2
    duplicates = find_duplicate_stems(originals)
    if duplicates:
        for stem, paths in duplicates.items():
            logger.error(
                "Duplicate original stem %r (%s); rename one before evaluation.",
                stem, ", ".join(p.name for p in paths),
            )
        return 2

    args.api_key = getattr(args, "api_key", None) or LLM_JUDGE_API_KEY
    missing = [name for name in ("base_url", "model", "api_key") if not getattr(args, name)]
    if missing:
        logger.error("Missing judge configuration: %s (set via CLI or .env)", ", ".join(missing))
        return 2

    try:
        system_prompt = load_prompt(args.prompt)
    except OSError as exc:
        logger.error("Failed to load prompt file %s: %s", args.prompt, exc)
        return 2
    logger.info("Using prompt %s; %d original(s)", args.prompt, len(originals))

    run_date = datetime.now().strftime(DATE_FORMAT)
    worst_rc = 0
    evaluated = 0

    http_client = httpx.Client(verify=args.ca_bundle or True, timeout=args.request_timeout)
    with OpenAI(
        base_url=openai_base_url(args.base_url),
        api_key=args.api_key,
        http_client=http_client,
    ) as client:
        for original in originals:
            if translated_is_file:
                matches = [args.translated]
            else:
                matches = find_matching_translations(original.stem, args.translated)
            if not matches:
                logger.warning("No matching translation for %s in %s; skipping.", original.name, args.translated)
                worst_rc = max(worst_rc, 1)
                continue

            try:
                original_pages = render_original_pages(original, dpi=args.render_dpi)
            except Exception as exc:  # pragma: no cover - depends on file contents
                logger.error("Failed to render %s: %s", original.name, exc)
                worst_rc = 2
                continue

            for translated_md in matches:
                evaluated += 1
                logger.info("=== Evaluating %s + %s ===", original.name, translated_md.name)
                rc = evaluate_pair(
                    client,
                    original=original,
                    original_pages=original_pages,
                    translated_md=translated_md,
                    system_prompt=system_prompt,
                    run_date=run_date,
                    args=args,
                )
                worst_rc = max(worst_rc, rc)

    if evaluated == 0:
        logger.error("No (original, translation) pairs were evaluated.")
        return 2
    logger.info("Evaluation complete: %d pair(s) across %d original(s).", evaluated, len(originals))
    return worst_rc


# --- CLI --------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate translated Markdown against the original "
        "(PDF/PNG/JPEG) with an LLM judge and write one JSON report per "
        "translation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-O",
        "--original",
        required=True,
        type=Path,
        help="Original PDF/PNG/JPEG file, or a directory of them.",
    )
    parser.add_argument(
        "-T",
        "--translated",
        required=True,
        type=Path,
        help="Directory of translated Markdown files (every file generated "
        "from an original is evaluated), or a single .md file when "
        "--original is a single file.",
    )
    parser.add_argument(
        "-r",
        "--result-dir",
        dest="result_dir",
        required=True,
        type=Path,
        help="Folder where the JSON evaluation report is written.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=Path,
        default=LLM_JUDGE_PROMPT,
        help="Path to the system prompt Markdown file (prompts/ folder).",
    )
    parser.add_argument(
        "-u",
        "--base-url",
        default=LLM_JUDGE_URL,
        help="Base URL of the OpenAI-compatible (vLLM) endpoint, with or "
        "without the trailing /v1.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=LLM_JUDGE_MODEL_NAME,
        help="Model name served by the endpoint.",
    )
    parser.add_argument(
        "--api-key",
        default=argparse.SUPPRESS,
        help="API key; falls back to $LLM_JUDGE_API_KEY. vLLM ignores the value "
        "but requires a non-empty string.",
    )
    parser.add_argument(
        "--ca-bundle",
        default=CA_BUNDLE,
        help="Path to the CA bundle used to verify the endpoint's TLS certificate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=LLM_JUDGE_TEMPERATURE,
        help="Sampling temperature (0 = deterministic).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=LLM_JUDGE_MAX_TOKEN,
        help="Maximum number of tokens in the model's response.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=LLM_JUDGE_MAX_CHAR,
        help="Reject (instead of truncating) any markdown page exceeding this many characters (0 disables).",
    )
    parser.add_argument(
        "--render-dpi",
        type=int,
        default=LLM_JUDGE_RENDER_DPI,
        help="DPI used when rendering PDF pages to PNG images for the VLM (200 recommended).",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=LLM_JUDGE_REQUEST_TIMEOUT,
        help="Seconds to wait for the model response.",
    )
    parser.add_argument(
        "--frequency-penalty",
        type=float,
        default=LLM_JUDGE_FREQUENCY_PENALTY,
        help="Frequency penalty sent to the model (discourages repetition loops).",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=LLM_JUDGE_PRESENCE_PENALTY,
        help="Presence penalty sent to the model (discourages repetition loops).",
    )
    parser.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        type=lambda v: {"true": True, "false": False}[v.lower()],
        default=False,
        metavar="{true,false}",
        help="Value sent as chat_template_kwargs.enable_thinking.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
