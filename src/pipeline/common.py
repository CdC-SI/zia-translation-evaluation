"""Constants and helpers shared by every pipeline step.

Owns the translated-file naming convention
``{stem}_target-{language}_{strategy}[_fmt-{tag}]_{date}{suffix}`` so it is
built (translation) and parsed (evaluation, report) in exactly one place.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple, Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATE_FORMAT = "%Y%m%d_%H%M%S"
INPUT_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg")
# Divider between pages in translated Markdown.
MD_PAGE_BREAK = '<div style="page-break-after: always;"></div>'

_TARGET_MARKER = "_target-"


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )


def discover_inputs(path: Path) -> list[Path]:
    """Return ``path`` itself, or every file directly inside it, filtered to
    PDF/PNG/JPEG and sorted by name."""
    if path.is_dir():
        candidates = [p for p in path.glob("*") if p.is_file()]
    elif path.is_file():
        candidates = [path]
    else:
        return []
    return sorted(p for p in candidates if p.suffix.lower() in INPUT_SUFFIXES)


def find_duplicate_stems(paths: list[Path]) -> dict[str, list[Path]]:
    """Return ``stem -> paths`` for every stem shared by 2+ paths.

    Output names are built from the stem only, so ``invoice.pdf`` and
    ``invoice.png`` would overwrite each other's translations/reports.
    """
    by_stem: dict[str, list[Path]] = {}
    for path in paths:
        by_stem.setdefault(path.stem, []).append(path)
    return {stem: group for stem, group in by_stem.items() if len(group) > 1}


def sanitize(value: str) -> str:
    """Make ``value`` safe to embed in a file name."""
    cleaned = "".join(c if (c.isalnum() or c in "-._") else "-" for c in value.strip())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-_") or "x"


def build_output_name(
    source: Path,
    target_language: str,
    strategy: str,
    run_date: str,
    suffix: str,
    format_tag: Optional[str] = None,
) -> str:
    """Build ``{stem}_target-{language}_{strategy}[_fmt-{tag}]_{date}{suffix}``."""
    parts = [source.stem, f"target-{sanitize(target_language)}", sanitize(strategy)]
    if format_tag:
        parts.append(f"fmt-{sanitize(format_tag)}")
    parts.append(sanitize(run_date))
    return "_".join(parts) + suffix


class OutputName(NamedTuple):
    stem: str
    language: str
    strategy: str


def parse_output_name(name: str) -> Optional[OutputName]:
    """Inverse of ``build_output_name``; ``None`` if ``name`` doesn't follow it.

    Splits on the *last* ``_target-`` marker because the source stem may
    itself contain one (e.g. a re-translated file).
    """
    stem, marker, rest = Path(name).stem.rpartition(_TARGET_MARKER)
    if not marker:
        return None
    parts = rest.split("_")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return None
    return OutputName(stem, parts[0], parts[1])
