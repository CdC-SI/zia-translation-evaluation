"""Pydantic models for the LLM-as-a-judge evaluation report.

* **LLMPageReport** — passed to vLLM as ``response_format``. Contains only
  what the model fills in; no arithmetic and no pipeline-only metadata.
* **ParsedPageReport** — what ``evaluation.py`` writes to disk (one entry per
  page) after stamping in pipeline metadata, and what ``report.py`` loads.

Scoring is never stored per page: ``report.py`` sums penalties and words
across all pages of a document and applies
``max(0, 100 − ΣPenalty / ΣWords × 1000)``.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Dimension(str, Enum):
    ACC = "ACC"   # Accuracy
    FLU = "FLU"   # Fluency & Style
    FOR = "FOR"   # Formatting & Structure
    COM = "COM"   # Completeness


class ErrorType(str, Enum):
    MISTRANSLATION = "MISTRANSLATION"
    OMISSION = "OMISSION"
    ADDITION = "ADDITION"
    UNTRANSLATED = "UNTRANSLATED"
    GRAMMAR = "GRAMMAR"
    TERMINOLOGY = "TERMINOLOGY"
    STRUCTURE_LOSS = "STRUCTURE_LOSS"
    SEGMENTATION = "SEGMENTATION"
    HALLUCINATION = "HALLUCINATION"


class Severity(str, Enum):
    MINOR = "MINOR"      # weight 1
    MAJOR = "MAJOR"      # weight 5
    CRITICAL = "CRITICAL"  # weight 25


class RootCause(str, Enum):
    TRANSLATION_MODEL = "TRANSLATION_MODEL"
    FORMATTING = "FORMATTING"
    NONE = "NONE"


class TranslationQuality(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class FormattingQuality(str, Enum):
    HIGH = "HIGH"
    DEGRADED = "DEGRADED"
    POOR = "POOR"


class OverallRisk(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class ErrorLocation(BaseModel):
    """Pinpoints the error using exact verbatim spans — no fuzzy descriptions.

    Empty strings are intentionally still allowed here: an OMISSION error has
    no target_substring (nothing was translated), and an ADDITION error has
    no source_substring (nothing to point to in the source). Every other
    error type must populate both.
    """
    source_substring: str = Field(
        description="Verbatim span from the SOURCE text that contains the error. "
        "Empty only for ADDITION errors."
    )
    target_substring: str = Field(
        description="Verbatim span from the TRANSLATED text that contains the error. "
        "Empty only for OMISSION errors."
    )


class TranslationError(BaseModel):
    """
    Field order is intentional: the model writes `evidence` first so it anchors
    its own reasoning before committing to a dimension / severity classification.
    """
    error_id: str = Field(min_length=1, description="Unique identifier within the segment, e.g. E01.")
    evidence: str = Field(
        min_length=1,
        description=(
            "Write this FIRST. Quote the relevant spans from both original and "
            "translation that reveal the problem, then use that evidence to drive "
            "the classification below. Must never be empty."
        )
    )
    justification: str = Field(
        min_length=1,
        description=(
            "A short, single-sentence explanation of what went wrong and why it "
            "maps to this dimension and severity. Written after evidence, before "
            "the classification labels. Must never be empty."
        )
    )
    dimension: Dimension
    type: ErrorType
    severity: Severity
    location: ErrorLocation
    root_cause: RootCause


class Comparison(BaseModel):
    original: str = Field(
        description="Source text for this segment; empty for a wholly added segment."
    )
    final_translation: str = Field(
        description="Translated text for this segment; empty for a wholly omitted segment."
    )


class Segment(BaseModel):
    segment_id: str = Field(description="e.g. paragraph_1 or section_2.3")
    comparison: Comparison
    errors: List[TranslationError] = Field(
        default_factory=list,
        description="Empty list if the segment has no errors.",
    )


class LLMMetadata(BaseModel):
    """Metadata fields the LLM judge is asked to produce."""
    source_language: str = Field(description="Detected ISO 639-1 code, e.g. sr.")
    target_language: str = Field(
        description=(
            "Copy EXPECTED_TARGET_LANGUAGE exactly as provided — do not detect "
            "or substitute your own language guess. This value is overwritten "
            "by the pipeline regardless, but must still be populated."
        )
    )
    pipeline: str = Field(default="OCR + Translation")
    evaluator: str = Field(default="LLM-as-a-Judge (MQM)")


class Metadata(LLMMetadata):
    """Full stored metadata, including fields stamped in by the pipeline."""
    translation_word_count: int = Field(
        ge=0,
        strict=True,
        description=(
            "MQM score denominator, computed by the pipeline from the source "
            "page (text layer / OCR), falling back to the translated page."
        ),
    )
    judge_model: str = Field(description="Name of the LLM judge model used for this evaluation.")
    prompt_hash: str = Field(
        description="Short hash of the system prompt content, to detect prompt drift across runs."
    )
    temperature: float = Field(description="Sampling temperature used for this evaluation request.")


class Summary(BaseModel):
    translation_quality: TranslationQuality
    formatting_quality: FormattingQuality
    pipeline_assessment: str = Field(
        description="One-sentence overall assessment for this page."
    )
    overall_risk: OverallRisk


# ---------------------------------------------------------------------------
# Top-level reports
# ---------------------------------------------------------------------------

class BasePageReport(BaseModel):
    """Fields shared by both the LLM output and the final stored report."""
    document_id: str = Field(
        description="Page reference, e.g. weisungen_1_p1. Stamped by the pipeline."
    )
    page: int = Field(description="1-based page number.")
    segments: List[Segment] = Field(
        description="One object per logical paragraph or section of the page."
    )
    summary: Summary


class LLMPageReport(BasePageReport):
    """Schema passed to vLLM as ``response_format``.

    ``summary`` is optional so a page truncated before the summary block
    still validates; the segments/errors that drive scoring are preserved.
    """
    metadata: LLMMetadata
    summary: Optional[Summary] = None


class ParsedPageReport(BasePageReport):
    """Page report written to disk by ``evaluation.py`` and loaded by
    ``report.py``; carries the full, pipeline-stamped ``Metadata``."""
    metadata: Metadata
    summary: Optional[Summary] = None
