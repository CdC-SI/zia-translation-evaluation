#!/usr/bin/env python3
"""Translation evaluation pipeline.

This script sends PDF documents to the Zia translation endpoint and collects the
translated PDFs into a results folder, giving each output a normalized file name
that encodes the target language, the translation *strategy* and the run date.

How it works
------------
The endpoint translates an uploaded PDF and writes the result to a folder that is
configured *on the server side* (it is not part of the request). Because of that,
the script:

1. POSTs each input PDF together with the ``targetLanguage`` and ``strategy``
   fields.
2. Detects the translated PDF the server just wrote to its output folder
   (``--server-output-dir``). As a convenience it also handles servers that
   return the PDF directly in the HTTP response body.
3. Copies that translated PDF into the results folder (default ``data/translations``)
   using the name ``{original_stem}_{language}_{strategy}_{date}.pdf``.

The *strategy* (``single`` or ``dual``) is sent to the endpoint as the
``strategy`` field, and is also used to tag the produced file names so
different runs can be compared.

Examples
--------
Translate every PDF in ``data/pdf`` to French, tagging the run as ``baseline`` and
picking up the files the server wrote to ``/tmp/translations``::

    python translate.py \
        --input data/pdf \
        --target-language fr \
        --strategy baseline \
        --server-output-dir /tmp/translations

Translate a single file::

    python translate.py -i data/pdf/pdf_01.pdf -l fr -s baseline -o /tmp/translations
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
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import requests
from dotenv import load_dotenv

# Ensure the project root is on sys.path and load environment variables from
# a `.env` file (if present) before defaults are computed below.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
load_dotenv(_PROJECT_ROOT / ".env")

# Reuse the same page-break marker evaluation.py splits translated Markdown on,
# so a markdown file built from /text SSE events is indistinguishable from one
# produced by the /md endpoint.
from src.pipeline.evaluation import MD_PAGE_BREAK

# --- Defaults ---------------------------------------------------------------
# Every DEFAULT_* value can be overridden via an environment variable of the
# same name (e.g. in a `.env` file at the project root). See `.env.example`.

ZIA_TRANSLATION_URL = os.getenv("ZIA_TRANSLATION_URL", "http://localhost:8080/zia-trad/api/translation")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "300.0"))  # seconds to wait for each HTTP response
POLL_TIMEOUT = float(os.getenv("POLL_TIMEOUT", "600.0"))     # overall seconds to wait for a job to finish
POLL_INITIAL_INTERVAL = float(os.getenv("POLL_INITIAL_INTERVAL", "1.0"))   # first delay between status polls
POLL_MAX_INTERVAL = float(os.getenv("POLL_MAX_INTERVAL", "30.0"))      # cap for the exponentially growing delay
POLL_BACKOFF_FACTOR = float(os.getenv("POLL_BACKOFF_FACTOR", "2.0"))     # multiply the delay by this after each poll
DATE_FORMAT = "%Y%m%d_%H%M%S"
PDF_SUFFIX = ".pdf"
PDF_MAGIC = b"%PDF"

# Job status values reported by GET .../{jobId}/status.
# Documented contract: status is one of PENDING, PROCESSING, COMPLETED, FAILED.
STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"

# If the result of the translation should be in markdown, PDF or streamed text
# (SSE) format.
class OutputFormat(StrEnum):
    MD = "md"
    PDF = "pdf"
    TEXT = "text"

class Strategy(StrEnum):
    SINGLE = "single"
    DUAL = "dual"

# PENDING/PROCESSING are non-terminal (keep polling); the others are terminal.
PENDING_STATUSES = frozenset({STATUS_PENDING, STATUS_PROCESSING})
SUCCESS_STATUSES = frozenset({STATUS_COMPLETED})
FAILURE_STATUSES = frozenset({STATUS_FAILED})

# A 404 means the job id is unknown. It can briefly occur right after the job is
# accepted, so tolerate this many consecutive 404s before failing fast.
NOT_FOUND_GRACE = 3

logger = logging.getLogger("zia-eval")


@dataclass
class TranslationResult:
    """Outcome of translating a single source document."""

    source: Path
    output: Optional[Path]
    ok: bool
    detail: str = ""


class TranslationStreamError(Exception):
    """Raised when the ``/text`` SSE stream reports an ``error`` event, or ends
    without ever sending a ``complete`` event."""


# --- File helpers -----------------------------------------------------------

def build_translation_url(base_url: str, output_format: OutputFormat) -> str:
    """
    Build the translation URL by appending the output format to the base URL.
    """
    return f"{base_url}/{output_format.lower()}"

def build_download_url(base_url: str, job_id: str) -> str:
    """Build the url top download the translation job."""
    return f"{base_url}/jobs/{job_id}"

VALID_INPUT_SUFFIXES = (PDF_SUFFIX, ".png", ".jpg", ".jpeg")


def discover_inputs(input_path: Path) -> List[Path]:
    """Return the list of PDF, PNG or JPEG files to translate.

    ``input_path`` may be a single file or a directory containing such files.
    When given a directory, every file with a ``.pdf``, ``.png``, ``.jpg`` or
    ``.jpeg`` suffix (case-insensitive) is returned in sorted order.
    """
    if input_path.is_dir():
        candidates = [
            p for p in input_path.glob("*")
            if p.is_file() and p.suffix.lower() in VALID_INPUT_SUFFIXES
        ]
        return sorted(candidates)
    if input_path.is_file() and input_path.suffix.lower() in VALID_INPUT_SUFFIXES:
        return [input_path]
    return []


def find_duplicate_stems(inputs: List[Path]) -> dict[str, List[Path]]:
    """Return a mapping of ``stem -> paths`` for every stem shared by 2+ inputs.

    Output filenames are built from ``source.stem`` alone (see
    ``build_output_name``), so e.g. ``invoice.pdf`` and ``invoice.png``
    would otherwise produce the exact same output filename: the later
    download silently overwrites the first while both are reported
    successful, and evaluation would match that one translation to both
    originals. Empty if every input has a unique stem.
    """
    by_stem: dict[str, List[Path]] = {}
    for path in inputs:
        by_stem.setdefault(path.stem, []).append(path)
    return {stem: paths for stem, paths in by_stem.items() if len(paths) > 1}


def sanitize(value: str) -> str:
    """Make ``value`` safe to embed in a file name."""
    cleaned = "".join(
        char if (char.isalnum() or char in "-._") else "-"
        for char in value.strip()
    )
    # Collapse repeated separators and trim leading/trailing ones.
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-_") or "x"


def build_output_name(
    source: Path,
    target_language: str,
    strategy: str,
    run_date: str,
    output_suffix: str,
    format_tag: Optional[str] = None,
) -> str:
    """Build ``{stem}_target-{language}_{strategy}_{date}{suffix}`` for ``source``.

    When ``format_tag`` is given, an extra ``fmt-{format_tag}`` segment is
    inserted between ``strategy`` and ``date`` (e.g. so a ``/text``-endpoint
    markdown output never collides with / overwrites a same-named ``/md``
    output produced into the same directory). Omitting it keeps the filename
    identical to today's ``md``/``pdf`` naming.
    """
    parts = [
        source.stem,
        f"target-{sanitize(target_language)}",
        sanitize(strategy),
    ]
    if format_tag:
        parts.append(f"fmt-{sanitize(format_tag)}")
    parts.append(sanitize(run_date))
    return "_".join(parts) + output_suffix


def response_is_pdf(response: requests.Response) -> bool:
    """Heuristically decide whether ``response`` carries a PDF body."""
    content_type = response.headers.get("Content-Type", "").lower()
    if "application/pdf" in content_type:
        return True
    # Some servers reply with octet-stream; fall back to the PDF magic header.
    return response.content[:4] == PDF_MAGIC


# --- Asynchronous job polling ----------------------------------------------

def build_status_url(base_url: str, job_id: str) -> str:
    """Build the status URL ``{base}/{jobId}/status`` for a translation job."""
    return f"{base_url}/jobs/{job_id}/status"


def extract_job_id(payload: object) -> Optional[str]:
    """Pull a job id out of a JSON response payload, tolerating key variants."""
    if not isinstance(payload, dict):
        return None
    for key in ("jobId", "job_id", "id", "uuid", "taskId", "task_id"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def poll_job_status(
    session: requests.Session,
    status_url: str,
    *,
    timeout: float,
    initial_interval: float,
    max_interval: float,
    backoff_factor: float,
    request_timeout: float,
) -> tuple[bool, str, Dict]:
    """Poll ``status_url`` until the job reaches a terminal state.

    Uses *exponential backoff*: the delay starts at ``initial_interval`` and is
    multiplied by ``backoff_factor`` after every poll, capped at ``max_interval``.

    Status semantics follow the endpoint contract:

    * ``200 OK`` with ``status`` ``PENDING`` or ``PROCESSING`` -> keep polling.
    * ``200 OK`` with ``status`` ``COMPLETED`` -> success (terminal).
    * ``200 OK`` with ``status`` ``FAILED`` -> failure (terminal).
    * ``404 Not Found`` -> the job id is unknown. Tolerated for a few consecutive
      polls (it can race with job creation), then treated as a failure.

    Transient connection errors and other ``>= 400`` responses are retried until
    ``timeout`` seconds elapse. Returns ``(ok, status, payload)`` where ``ok`` is
    ``True`` only for a terminal *success* status.
    """
    deadline = time.monotonic() + timeout
    interval = max(initial_interval, 0.0)
    last_status = "UNKNOWN"
    last_payload: Dict = {}
    consecutive_not_found = 0

    while True:
        now = time.monotonic()
        remaining = deadline - now
        if remaining <= 0:
            return False, f"timeout (last status: {last_status})", last_payload

        # Cap this request's timeout to the remaining overall budget so a
        # single slow/hanging GET issued right at the deadline cannot add a
        # full extra `request_timeout` (e.g. 300s) past `timeout`, and so a
        # response that only arrives after the overall deadline isn't
        # treated as success.
        this_request_timeout = min(request_timeout, remaining)
        try:
            response = session.get(status_url, timeout=this_request_timeout)
        except requests.RequestException as exc:
            last_status = f"request error: {exc}"
        else:
            if response.status_code == 404:
                # The job id is unknown; tolerate a brief window after creation.
                consecutive_not_found += 1
                last_status = "HTTP 404 (job not found)"
                if consecutive_not_found >= NOT_FOUND_GRACE:
                    return False, "job not found (HTTP 404)", last_payload
            elif response.status_code >= 400:
                # Other server-side errors (e.g. 5xx) may be transient; retry.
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
                    if status in SUCCESS_STATUSES:
                        return True, status, payload
                    if status in FAILURE_STATUSES:
                        return False, status, payload
                    if status and status not in PENDING_STATUSES:
                        # Unknown status: treat as non-terminal but flag it.
                        logger.warning("Unexpected job status %r; still polling", status)

        now = time.monotonic()
        if now >= deadline:
            return False, f"timeout (last status: {last_status})", last_payload

        sleep_for = min(interval, deadline - now)
        logger.info(
            "Job not finished (status=%s); next poll in %.1fs", last_status, sleep_for
        )
        time.sleep(sleep_for)
        interval = min(interval * backoff_factor, max_interval) if interval > 0 else max_interval


# --- Core pipeline ----------------------------------------------------------

def download_translated_file(
    job_id: str, 
    dest_file_path: str, 
    base_url: str,
    request_timeout: float) -> None:
    """
    Downloads a translated file from the translation API and saves it locally.
    
    Returns:
        Path: The local path to the saved file if successful.
        None: If the download failed due to an API error.
    """
    download_url = build_download_url(base_url, job_id)
    headers = {}  # Add {"Authorization": "Bearer <token>"} here once auth is required.
    
    try:
        # stream=True is ideal for files to avoid loading the whole thing into memory
        response = requests.get(download_url, headers=headers, stream=True, timeout=request_timeout)
        
        # Handle specific API states based on status codes
        if response.status_code == 404:
            logger.error(f"Download failed: Unknown job ID '{job_id}'.")
        elif response.status_code == 409:
            logger.warning(f"Download pending: Job '{job_id}' is still PENDING or PROCESSING.")
        elif response.status_code == 422:
            logger.error(f"Download failed: The translation job '{job_id}' FAILED during processing.")
        elif response.status_code == 410:
            logger.error(f"Download failed: Job record exists, but the file is GONE (expired).")
            
        # Raise an exception for any other 4xx/5xx errors we didn't explicitly catch
        response.raise_for_status()
        
        # --- 200 OK: Process the file download ---
        # Stream chunks to a temporary, non-Markdown-suffixed path first so a
        # dropped connection mid-stream can never leave a truncated file
        # sitting at the final ``.md`` name — evaluation discovers
        # translations by globbing for ``*.md`` files, so a partial file
        # published under the real name would silently be picked up and
        # evaluated as if it were a complete translation. Only rename it
        # into place once the download has fully completed.
        dest_path = Path(dest_file_path)
        tmp_path = dest_path.with_name(dest_path.name + ".part")
        try:
            with tmp_path.open("wb") as file:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:  # filter out keep-alive new chunks
                        file.write(chunk)
            tmp_path.replace(dest_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        logger.info(f"Successfully downloaded: {job_id} to {dest_file_path}")

    except requests.exceptions.RequestException as e:
        logger.error(f"Network or connection error occurred while fetching job {job_id}: {e}")
        raise


# --- /text SSE streaming -----------------------------------------------------

def parse_sse_stream(lines: Iterable[Optional[str]]) -> Iterator[Tuple[str, dict]]:
    """Parse a raw SSE line stream into ``(event, payload)`` pairs.

    Expects lines as produced by ``requests.Response.iter_lines(decode_unicode=True)``:
    an ``event:`` line, one or more ``data:`` lines, then a blank line
    terminating the message. Comment lines (starting with ``:``) are ignored.
    Per the SSE spec, multiple ``data:`` lines within the same message are
    accumulated and joined with ``\\n`` before being treated as the message
    payload (a single ``data_line`` would otherwise keep only the last line,
    breaking valid multiline JSON). A message whose accumulated ``data:``
    lines are not valid JSON is logged and skipped rather than raising, so a
    single malformed message cannot abort an otherwise healthy stream. Yields
    every event type verbatim (``token``, ``page``, ``complete``, ``error``,
    ...); callers decide which to act on.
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


def collect_text_translation(response: requests.Response) -> Tuple[Dict[int, str], int]:
    """Consume a ``/text`` SSE response and return ``(pages_text, total_pages)``.

    Only ``page`` events are used to build the per-page text (``token`` events
    are incremental chunks meant for live display and are intentionally
    ignored here). Raises ``TranslationStreamError`` if the server emits an
    ``error`` event, if the stream ends without ever sending a ``complete``
    event, if any page number in ``1..total_pages`` never received a
    ``page`` event (including one dropped because its SSE payload was
    malformed) -- such a gap is client-side data loss, not an empty page, and
    must not be silently scored by evaluation as a translation omission --
    or if a ``page`` event's payload is missing its ``text`` field (or
    carries a non-string one). A page whose ``page`` event explicitly
    carries ``text: ""`` is still accepted as a legitimately empty page;
    only an outright missing/malformed ``text`` field is rejected, since
    defaulting that to ``""`` would turn missing response data into a
    silently "successful" empty translation.
    """
    pages_text: Dict[int, str] = {}
    total_pages: Optional[int] = None

    # `requests` derives the decoding charset for `iter_lines(decode_unicode=True)`
    # from the Content-Type header, falling back to ISO-8859-1 for `text/*`
    # responses that don't specify one (RFC 2616 default) -- which
    # `text/event-stream` typically doesn't. The server actually sends UTF-8
    # JSON, so without this override every non-ASCII character comes out
    # mojibake'd (e.g. "é" -> "Ã©").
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


def build_markdown_from_pages(pages_text: Dict[int, str], total_pages: int) -> str:
    """Join per-page text into a single Markdown document.

    Uses the same ``MD_PAGE_BREAK`` divider evaluation.py's
    ``split_markdown_pages`` splits on, so the result is indistinguishable
    from a ``/md``-endpoint translation.
    """
    ordered_pages = [pages_text[page_number] for page_number in range(1, total_pages + 1)]
    return f"\n{MD_PAGE_BREAK}\n".join(ordered_pages)


def _translate_one_text(
    session: requests.Session,
    source: Path,
    *,
    translation_url: str,
    target_language: str,
    strategy: str,
    run_date: str,
    output: Path,
    content_type: str,
    request_timeout: float,
) -> TranslationResult:
    """Translate ``source`` via the synchronous ``/text`` SSE endpoint.

    Unlike the async job flow, this is a single POST whose response body
    *is* the result (a stream of SSE events) — there is no jobId, no
    polling, and no separate download step.
    """
    try:
        with source.open("rb") as handle:
            response = session.post(
                translation_url,
                files={"file": (source.name, handle, content_type)},
                data={"targetLanguage": target_language, "strategy": strategy},
                stream=True,
                timeout=request_timeout,
            )
            if response.status_code >= 400:
                snippet = response.text[:200].replace("\n", " ")
                return TranslationResult(
                    source,
                    None,
                    False,
                    f"server returned HTTP {response.status_code}: {snippet}",
                )
            pages_text, total_pages = collect_text_translation(response)
    except requests.RequestException as exc:
        return TranslationResult(source, None, False, f"request failed: {exc}")
    except TranslationStreamError as exc:
        return TranslationResult(source, None, False, f"stream failed: {exc}")

    markdown = build_markdown_from_pages(pages_text, total_pages)

    dest_path = output / build_output_name(
        source, target_language, strategy, run_date, ".md", format_tag="text"
    )
    tmp_path = dest_path.with_name(dest_path.name + ".part")
    try:
        tmp_path.write_text(markdown, encoding="utf-8")
        tmp_path.replace(dest_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    logger.info("Successfully streamed %s (%d page(s)) to %s", source.name, total_pages, dest_path)
    return TranslationResult(source, dest_path, True, f"Successfully translated {source.name}")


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
    """Translate a single PDF and copy the result into ``output``.

    The endpoint is asynchronous: it answers ``202 Accepted`` with a ``jobId``.
    We then poll ``GET {url}/{jobId}/status`` with exponential backoff until the
    job reaches a terminal state, and finally collect the translated PDF.
    """
    logger.info("Translating %s -> %s [format=%s]", source.name, target_language, output_format)

    # Derive the output file suffix from the requested format.
    output_suffix = "." + output_format.lower()

    # Pick the correct MIME type based on the file extension.
    mime_types = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }
    content_type = mime_types.get(source.suffix.lower(), "application/octet-stream")

    translation_url = build_translation_url(url, output_format)

    if output_format == OutputFormat.TEXT:
        return _translate_one_text(
            session,
            source,
            translation_url=translation_url,
            target_language=target_language,
            strategy=strategy,
            run_date=run_date,
            output=output,
            content_type=content_type,
            request_timeout=request_timeout,
        )

    try:
        with source.open("rb") as handle:
            response = session.post(
                translation_url,
                files={"file": (source.name, handle, content_type)},
                data={"targetLanguage": target_language, "strategy": strategy},
                timeout=request_timeout,
            )
    except requests.RequestException as exc:
        return TranslationResult(source, None, False, f"request failed: {exc}")

    if response.status_code >= 400:
        snippet = response.text[:200].replace("\n", " ")
        return TranslationResult(
            source,
            None,
            False,
            f"server returned HTTP {response.status_code}: {snippet}",
        )

    # Case 1: the endpoint returned the translated PDF directly in the response.

    try:
        accept_payload = response.json()
    except ValueError:
        accept_payload = None

    job_id = extract_job_id(accept_payload)

    if job_id is None:
        logger.error(
            "Aborting file download: Response did not contain a jobId. Payload=%s", accept_payload
        )
        return TranslationResult(source, None, False, "response did not contain a jobId")

    initial_status = str((accept_payload or {}).get("status", "?"))
    status_url = build_status_url(url, job_id)
    logger.info(
        "Job %s accepted (status=%s); polling %s", job_id, initial_status, status_url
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
        message = ""
        if isinstance(status_payload, dict):
            message = str(
                status_payload.get("message") or status_payload.get("error") or ""
            )
        detail = f"job {job_id} did not succeed: {status}"
        if message:
            detail += f" ({message})"
        return TranslationResult(source, None, False, detail)

    logger.info("Job %s finished with status=%s", job_id, status)
    
    dest_file_path = output / build_output_name(source, target_language, strategy, run_date, output_suffix)

    try:
        download_translated_file(
            job_id=job_id,
            dest_file_path=dest_file_path,
            base_url=url,
            request_timeout=request_timeout,
        )
    except Exception as e:
        return TranslationResult(source, None, False, f"could not downlopad translation jon {job_id}: {e}")
    return TranslationResult(source, dest_file_path, True, f"Successfully translated {source.name}")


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

    results: List[TranslationResult] = []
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
        help="PDF file or directory of PDFs to translate.",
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
        help="Output format sent to the endpoint as 'outputFormat' (md or pdf), "
        "or 'text' to call the synchronous /text SSE endpoint instead and "
        "write the streamed per-page text into a Markdown file.",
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
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
