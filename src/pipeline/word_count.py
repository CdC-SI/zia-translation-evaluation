#!/usr/bin/env python3
"""Deterministic Unicode-aware word counting for translated Markdown text.

The LLM judge used to be asked to report ``evaluation_word_count`` itself,
but LLMs are not reliable exact word counters. This module provides a
deterministic, Python-side replacement: ``count_translation_words()``.

The counter must work correctly across all evaluation languages, including
(but not limited to) French, German, Italian, Spanish, Portuguese, Albanian,
Turkish (``ç ğ ı İ ö ş ü``) and Serbo-Croatian (``č ć š ž đ``). It therefore
relies on Unicode-aware regex character classes (``\\w`` with the ``re.UNICODE``
flag, which is implicit in Python 3 ``str`` patterns) rather than an
ASCII-only ``[A-Za-z]`` pattern.
"""

from __future__ import annotations

import re
import unicodedata

# --- Cleanup patterns --------------------------------------------------------

# HTML page-break divider inserted between pages by the translation pipeline.
_PAGE_BREAK_RE = re.compile(
    r'<div\s+style=["\']page-break-after:\s*always;?["\']\s*></div>',
    re.IGNORECASE,
)

# Any remaining HTML tags (defensive: strip generically, not just page
# breaks). Requires an actual tag shape (an optional '/' then a letter
# immediately after '<') so ordinary comparison text like "x < 5 et y > 3"
# is never mistaken for a tag and its visible words stripped away.
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")

# Markdown inline links (``[label](url "title")``) and images
# (``![alt](url "title")``): keep only the visible label/alt text and drop
# the URL destination (and optional title), so e.g. a link's target URL is
# never counted as part of the translated content's word count.
_MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")

# Markdown reference-style links (``[label][ref]``) and link reference
# definitions (``[ref]: url "title"``): keep only the label for the former;
# drop reference definitions entirely since they carry no visible content.
_MD_REF_LINK_RE = re.compile(r"\[([^\]]*)\]\[[^\]]*\]")
_MD_REF_DEF_RE = re.compile(r'(?m)^\s*\[[^\]]+\]:\s*\S+(?:\s+["\'(].*?["\')])?\s*$')

# Markdown formatting markers: headings/emphasis (#, *, _, ~) and code fences
# / inline code (`). These are stripped as standalone punctuation but must
# not eat the underscores/asterisks used inside actual words (rare, but we
# only strip runs of these symbols, not word-internal single characters).
_MD_MARKERS_RE = re.compile(r"[#*_~`]+")

# A "word" is a run of Unicode letters/digits/marks, optionally joined by a
# single internal apostrophe (') or hyphen (-) so that "l'entreprise" and
# "state-of-the-art" each count as one word, while stray leading/trailing
# apostrophes or hyphens are not required.
#
# \w in a Python `str` pattern is Unicode-aware by default (matches letters
# from any script, including accented Latin, Turkish ı/İ/ğ/ş/ç/ö/ü and
# Serbo-Croatian č/ć/š/ž/đ), so no explicit ASCII ranges are needed.
_WORD_RE = re.compile(r"\w+(?:[-'’]\w+)*", re.UNICODE)


def count_plain_words(text: str) -> int:
    """Return a deterministic word count for plain (non-Markdown) ``text``.

    Use this for text extracted directly from a document's native text
    layer (PyMuPDF) or via OCR — ordinary prose, not pipeline-produced
    Markdown. Unlike ``count_translation_words``, no Markdown/HTML cleanup
    is applied here: that cleanup targets pipeline-generated syntax and
    would otherwise corrupt ordinary prose that happens to contain
    ``< > # * _ ~ ` `` characters (e.g. "Si x < 5 et y > 3 alors continuer"
    would lose "5 et y" to the HTML-tag stripper).

    Steps:
        1. Normalize to NFC (Unicode Normalization Form C) — see
           ``count_translation_words`` for why this matters.
        2. Count runs of Unicode word characters, treating a single internal
           apostrophe or hyphen as part of the same word.

    Args:
        text: Raw plain text for a single page.

    Returns:
        The number of words found.
    """
    if not text:
        return 0
    cleaned = unicodedata.normalize("NFC", text)
    return len(_WORD_RE.findall(cleaned))


def count_translation_words(text: str) -> int:
    r"""Return a deterministic count of words in translated Markdown ``text``.

    Steps:
        1. Normalize to NFC (Unicode Normalization Form C). Python's `\w`
           matches a base letter and a following combining mark as two
           separate word characters, so canonically equivalent NFD text
           (e.g. decomposed "e" + combining acute accent) would otherwise
           be split into more "words" than its precomposed NFC form of the
           exact same text.
        2. Replace Markdown links/images with just their visible label/alt
           text, dropping the URL destination (and reference-style link
           definitions entirely) — so e.g. ``[Genève](https://example.com/a)``
           contributes its one-word label instead of five words including
           the URL.
        3. Strip the HTML page-break divider(s) and any other HTML tags.
        4. Strip Markdown formatting markers (``# * _ ~ ` ``).
        5. Count runs of Unicode word characters, treating a single internal
           apostrophe or hyphen as part of the same word (so ``l'entreprise``
           and ``state-of-the-art`` each count as one word).

    Works for Latin-script languages with diacritics (French, German,
    Italian, Spanish, Portuguese, Albanian, Turkish) as well as
    Serbo-Croatian diacritics (č, ć, š, ž, đ), since it relies on Python's
    Unicode-aware ``\\w`` rather than an ASCII-only character class.

    Args:
        text: Raw translated Markdown for a single page (untruncated).

    Returns:
        The number of words found; 0 for empty/whitespace-only input.
    """
    if not text:
        return 0

    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _MD_REF_DEF_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_REF_LINK_RE.sub(r"\1", cleaned)
    cleaned = _PAGE_BREAK_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _MD_MARKERS_RE.sub(" ", cleaned)

    return len(_WORD_RE.findall(cleaned))
