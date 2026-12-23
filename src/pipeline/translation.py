#!/usr/bin/env python3
"""Send documents to the Zia translation endpoint and collect the results.

For every input file x target language x strategy:

* ``md`` / ``pdf`` format: POST to ``{url}/{format}``, which answers with a
  ``jobId``; poll ``{url}/jobs/{jobId}/status`` with exponential backoff
  until the job finishes, then download ``{url}/jobs/{jobId}``.
* ``text`` format: POST to ``{url}/text``, whose response is an SSE stream
  of ``page`` events; the pages are joined into a Markdown file.

Outputs are named ``{stem}_target-{language}_{strategy}[_fmt-text]_{date}.{ext}``
(see ``common.build_output_name``).

Example::

    uv run src/pipeline/translation.py -i data/pdfs -l fr it -s single dual -o data/translations
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import requests

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.pipeline.common import (
    DATE_FORMAT,
    MD_PAGE_BREAK,
    build_output_name,
    configure_logging,
    discover_inputs,
    find_duplicate_stems,
)

# --- Defaults (overridable via environment / .env) --------------------------

ZIA_TRANSLATION_URL = os.getenv("ZIA_TRANSLATION_URL", "http://localhost:8080/zia-trad/api/translation")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "300.0"))  # seconds to wait for each HTTP response
POLL_TIMEOUT = float(os.getenv("POLL_TIMEOUT", "600.0"))     # overall seconds to wait for a job to finish
POLL_INITIAL_INTERVAL = float(os.getenv("POLL_INITIAL_INTERVAL", "1.0"))   # first delay between status polls
POLL_MAX_INTERVAL = float(os.getenv("POLL_MAX_INTERVAL", "30.0"))      # cap for the exponentially growing delay
POLL_BACKOFF_FACTOR = float(os.getenv("POLL_BACKOFF_FACTOR", "2.0"))     # multiply the delay by this after each poll


class OutputFormat(StrEnum):
    MD = "md"
    PDF = "pdf"
    TEXT = "text"  # synchronous SSE endpoint, saved as Markdown


class Strategy(StrEnum):
    SINGLE = "single"
    DUAL = "dual"


# Job statuses reported by GET .../jobs/{jobId}/status.
PENDING_STATUSES = frozenset({"PENDING", "PROCESSING"})
SUCCESS_STATUS = "COMPLETED"
FAILURE_STATUS = "FAILED"

# A 404 can briefly occur right after the job is accepted; tolerate this many
# consecutive 404s before failing.
NOT_FOUND_GRACE = 3

MIME_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

logger = logging.getLogger("zia-eval")


@dataclass
class TranslationResult:
    """Outcome of translating a single source document."""

    source: Path
    output: Optional[Path]
    ok: bool
    detail: str = ""


class TranslationStreamError(Exception):
    """The ``/text`` SSE stream reported an error or was incomplete."""


def write_atomically(dest: Path, chunks: Iterable[bytes]) -> None:
    """Write to ``dest.part`` and rename on success, so evaluation (which
    globs ``*.md``) can never pick up a truncated file."""
    tmp_path = dest.with_name(dest.name + ".part")
    try:
        with tmp_path.open("wb") as fh:
            for chunk in chunks:
                fh.write(chunk)
        tmp_path.replace(dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# --- Asynchronous job polling ----------------------------------------------

def poll_job_status(
    session: requests.Session,
    status_url: str,
    *,
    timeout: float,
    initial_interval: float,
    max_interval: float,
    backoff_factor: float,
    request_timeout: float,
) -> tuple[bool, str, dict]:
    """Poll ``status_url`` with exponential backoff until the job finishes.

    Returns ``(ok, status, payload)``; ``ok`` is True only for COMPLETED.
    Transient errors and non-404 ``>= 400`` responses are retried until
    ``timeout``; a 404 is tolerated ``NOT_FOUND_GRACE`` times in a row.
    """
    deadline = time.monotonic() + timeout
    interval = max(initial_interval, 0.0)
    last_status = "UNKNOWN"
    last_payload: dict = {}
    consecutive_not_found = 0

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, f"timeout (last status: {last_status})", last_payload

        # Never let a single request overrun the overall deadline.
        try:
            response = session.get(status_url, timeout=min(request_timeout, remaining))
        except requests.RequestException as exc:
            last_status = f"request error: {exc}"
        else:
            if response.status_code == 404:
                consecutive_not_found += 1
                last_status = "HTTP 404 (job not found)"
                if consecutive_not_found >= NOT_FOUND_GRACE:
                    return False, "job not found (HTTP 404)", last_payload
            elif response.status_code >= 400:
                consecutive_not_found = 0
                last_status = f"HTTP {response.status_code}"
            else:
                consecutive_not_found = 0
                try:
                    payload = response.json()
                except ValueError:
                    payload = {}
                if isinstance(payload, dict):
                    last_payload = payload
                    status = str(payload.get("status", "")).strip().upper()
                    if status:
                        last_status = status
                    if status == SUCCESS_STATUS:
                        return True, status, payload
                    if status == FAILURE_STATUS:
                        return False, status, payload
                    if status and status not in PENDING_STATUSES:
                        logger.warning("Unexpected job status %r; still polling", status)

        now = time.monotonic()
        if now >= deadline:
            return False, f"timeout (last status: {last_status})", last_payload

        sleep_for = min(interval, deadline - now)
        logger.info("Job not finished (status=%s); next poll in %.1fs", last_status, sleep_for)
        time.sleep(sleep_for)
        interval = min(interval * backoff_factor, max_interval) if interval > 0 else max_interval


def download_translated_file(
    session: requests.Session,
    download_url: str,
    dest: Path,
    request_timeout: float,
) -> None:
    """Stream the finished job's file to ``dest``. Raises on any HTTP error
    (404 unknown job, 409 still running, 410 expired, 422 job failed, ...)."""
    response = session.get(download_url, stream=True, timeout=request_timeout)
    response.raise_for_status()
    write_atomically(dest, (chunk for chunk in response.iter_content(chunk_size=8192) if chunk))
    logger.info("Downloaded %s", dest)


# --- /text SSE streaming -----------------------------------------------------

def parse_sse_stream(lines: Iterable[Optional[str]]) -> Iterator[tuple[str, dict]]:
    """Parse raw SSE lines (``iter_lines(decode_unicode=True)``) into
    ``(event, payload)`` pairs.

    Multiple ``data:`` lines are joined with ``\\n`` per the SSE spec;
    comment lines are ignored; a message with non-JSON data is logged and
    skipped.
    """
    event: Optional[str] = None
    data_line: Optional[str] = None
    for raw_line in lines:
        if raw_line is None:
            continue
        if raw_line.startswith(":"):
            continue  # SSE comment/keep-alive line.
        if raw_line.startswith("event:"):
            event = raw_line[len("event:"):].strip()
        elif raw_line.startswith("data:"):
            value = raw_line[len("data:"):]
            if value.startswith(" "):
                value = value[1:]
            data_line = value if data_line is None else f"{data_line}\n{value}"
        elif raw_line == "":
            # Blank line terminates one SSE message.
            if event and data_line:
                try:
                    payload = json.loads(data_line)
                except json.JSONDecodeError:
                    logger.warning(
                        "Could not decode SSE 'data:' payload for event %r: %s", event, data_line
                    )
                else:
                    yield event, payload
            event, data_line = None, None


def collect_text_translation(response: requests.Response) -> tuple[dict[int, str], int]:
    """Consume a ``/text`` SSE response and return ``(pages_text, total_pages)``.

    Only ``page`` events are used (``token`` events are for live display).
    Raises ``TranslationStreamError`` on an ``error`` event, a missing
    ``complete`` event, a missing page in ``1..total_pages``, or a ``page``
    event without a string ``text``. ``text: ""`` is a valid empty page; a
    missing page is data loss and must not be scored as an omission.
    """
    pages_text: dict[int, str] = {}
    total_pages: Optional[int] = None

    # `text/event-stream` usually has no charset, so requests would decode as
    # ISO-8859-1 and mangle every non-ASCII character. The server sends UTF-8.
    response.encoding = "utf-8"

    for event, payload in parse_sse_stream(response.iter_lines(decode_unicode=True)):
        if event == "page":
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise TranslationStreamError("page event must contain a string 'text' field")
            page_number = payload.get("pageNumber")
            if type(page_number) is not int or page_number <= 0:
                raise TranslationStreamError("page event must contain a positive integer 'pageNumber'")
            pages_text[page_number] = payload["text"]
        elif event == "complete":
            if not isinstance(payload, dict):
                raise TranslationStreamError("complete event must contain an object payload")
            total_pages = payload.get("totalPages")
            if type(total_pages) is not int or total_pages <= 0:
                raise TranslationStreamError("complete event must contain a positive integer 'totalPages'")
        elif event == "error":
            message = payload.get("message") if isinstance(payload, dict) else None
            raise TranslationStreamError(message if isinstance(message, str) else "stream reported an error")
        # "token" events are ignored: production only needs the final per-page text.

    if total_pages is None:
        raise TranslationStreamError("stream ended without a 'complete' event")

    if any(page_number > total_pages for page_number in pages_text):
        raise TranslationStreamError("stream contains page numbers outside the declared 'totalPages'")
    for page_number in range(1, total_pages + 1):
        if page_number not in pages_text:
            raise TranslationStreamError(
                f"stream completed without a 'page' event for page {page_number}"
            )

    return pages_text, total_pages


def build_markdown_from_pages(pages_text: dict[int, str], total_pages: int) -> str:
    """Join per-page text with ``MD_PAGE_BREAK``, like the ``/md`` endpoint."""
    ordered_pages = [pages_text[page_number] for page_number in range(1, total_pages + 1)]
    return f"\n{MD_PAGE_BREAK}\n".join(ordered_pages)


# --- Core pipeline ----------------------------------------------------------

def translate_one(
    session: requests.Session,
    source: Path,
    *,
    url: str,
    target_language: str,
    output_format: OutputFormat,
    strategy: str,
    run_date: str,
    output: Path,
    request_timeout: float,
    poll_timeout: float,
    poll_initial_interval: float,
    poll_max_interval: float,
    poll_backoff_factor: float,
) -> TranslationResult:
    """Translate ``source`` and write the result into ``output``."""
    logger.info("Translating %s -> %s [format=%s]", source.name, target_language, output_format)
    is_text = output_format == OutputFormat.TEXT
    content_type = MIME_TYPES.get(source.suffix.lower(), "application/octet-stream")

    try:
        with source.open("rb") as handle:
            response = session.post(
                f"{url}/{output_format.value}",
                files={"file": (source.name, handle, content_type)},
                data={"targetLanguage": target_language, "strategy": strategy},
                stream=is_text,
                timeout=request_timeout,
            )
        if response.status_code >= 400:
            snippet = response.text[:200].replace("\n", " ")
            return TranslationResult(
                source, None, False, f"server returned HTTP {response.status_code}: {snippet}"
            )
        if is_text:
            pages_text, total_pages = collect_text_translation(response)
    except requests.RequestException as exc:
        return TranslationResult(source, None, False, f"request failed: {exc}")
    except TranslationStreamError as exc:
        return TranslationResult(source, None, False, f"stream failed: {exc}")

    if is_text:
        dest = output / build_output_name(
            source, target_language, strategy, run_date, ".md", format_tag="text"
        )
        markdown = build_markdown_from_pages(pages_text, total_pages)
        write_atomically(dest, [markdown.encode("utf-8")])
        logger.info("Streamed %s (%d page(s)) to %s", source.name, total_pages, dest)
        return TranslationResult(source, dest, True, f"Successfully translated {source.name}")

    # md / pdf: asynchronous job -> poll status -> download.
    try:
        accept_payload = response.json()
    except ValueError:
        accept_payload = None
    job_id = accept_payload.get("jobId") if isinstance(accept_payload, dict) else None
    if not isinstance(job_id, str) or not job_id.strip():
        logger.error("Response did not contain a jobId. Payload=%s", accept_payload)
        return TranslationResult(source, None, False, "response did not contain a jobId")
    job_id = job_id.strip()

    status_url = f"{url}/jobs/{job_id}/status"
    logger.info(
        "Job %s accepted (status=%s); polling %s",
        job_id, accept_payload.get("status", "?"), status_url,
    )
    ok, status, status_payload = poll_job_status(
        session,
        status_url,
        timeout=poll_timeout,
        initial_interval=poll_initial_interval,
        max_interval=poll_max_interval,
        backoff_factor=poll_backoff_factor,
        request_timeout=request_timeout,
    )
    if not ok:
        detail = f"job {job_id} did not succeed: {status}"
        message = status_payload.get("message") or status_payload.get("error")
        if message:
            detail += f" ({message})"
        return TranslationResult(source, None, False, detail)

    logger.info("Job %s finished with status=%s", job_id, status)
    dest = output / build_output_name(
        source, target_language, strategy, run_date, f".{output_format.value}"
    )
    try:
        download_translated_file(session, f"{url}/jobs/{job_id}", dest, request_timeout)
    except (requests.RequestException, OSError) as exc:
        return TranslationResult(source, None, False, f"could not download job {job_id}: {exc}")
    return TranslationResult(source, dest, True, f"Successfully translated {source.name}")


def run(args: argparse.Namespace) -> int:
    """Execute the pipeline for every discovered file x language x strategy combo."""
    input_path: Path = args.input
    output: Path = args.output

    inputs = discover_inputs(input_path)
    if not inputs:
        logger.error("No input files found at %s", input_path)
        return 2

    duplicate_stems = find_duplicate_stems(inputs)
    if duplicate_stems:
        for stem, paths in duplicate_stems.items():
            logger.error(
                "Duplicate input stem %r: %s all produce the same output "
                "filename and would overwrite each other / be ambiguously "
                "matched during evaluation. Rename one of them.",
                stem, ", ".join(p.name for p in paths),
            )
        return 2

    output.mkdir(parents=True, exist_ok=True)
    run_date = datetime.now().strftime(DATE_FORMAT)

    combos = list(itertools.product(args.target_language, args.strategy))
    logger.info(
        "Found %d input file(s); %d language/strategy combo(s); format=%s endpoint=%s",
        len(inputs),
        len(combos),
        args.output_format,
        ZIA_TRANSLATION_URL,
    )

    results: list[TranslationResult] = []
    with requests.Session() as session:
        for target_language, strategy in combos:
            logger.info("=== Combo: language=%s strategy=%s ===", target_language, strategy)
            for source in inputs:
                result = translate_one(
                    session,
                    source,
                    url=ZIA_TRANSLATION_URL,
                    target_language=target_language,
                    output_format=args.output_format,
                    strategy=strategy,
                    run_date=run_date,
                    output=output,
                    request_timeout=REQUEST_TIMEOUT,
                    poll_timeout=POLL_TIMEOUT,
                    poll_initial_interval=POLL_INITIAL_INTERVAL,
                    poll_max_interval=POLL_MAX_INTERVAL,
                    poll_backoff_factor=POLL_BACKOFF_FACTOR,
                )
                results.append(result)
                if not result.ok:
                    logger.error(
                        "FAILED %s [%s/%s]: %s", source.name, target_language, strategy, result.detail
                    )

    succeeded = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]

    logger.info("Done: %d succeeded, %d failed (out of %d total runs)", len(succeeded), len(failed), len(results))
    for result in succeeded:
        logger.info("  OK   %s -> %s", result.source.name, result.output)
    for result in failed:
        logger.info("  FAIL %s (%s)", result.source.name, result.detail)

    return 0 if not failed else 1


# --- CLI --------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send PDFs to the Zia translation endpoint and collect the "
        "translated files into the results folder.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        type=Path,
        help="PDF/image file or directory of them to translate.",
    )
    parser.add_argument(
        "-l",
        "--target-language",
        required=True,
        nargs="+",
        help="One or more target language codes passed to the endpoint (e.g. 'fr it de').",
    )
    parser.add_argument(
        "-s",
        "--strategy",
        required=True,
        type=Strategy,
        choices=list(Strategy),
        nargs="+",
        help="One or more translation strategies ('single'/'dual'). Sent to the "
        "endpoint as the 'strategy' field and also used to tag output file names.",
    )
    parser.add_argument(
        "-f",
        "--output-format",
        dest="output_format",
        type=OutputFormat,
        choices=list(OutputFormat),
        default=OutputFormat.MD,
        help="Endpoint to call: '{url}/md' or '{url}/pdf' (async job, downloaded "
        "file), or '{url}/text' (SSE stream, saved as Markdown).",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output",
        type=Path,
        required=True,
        help="Folder where renamed translated files are collected.",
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
