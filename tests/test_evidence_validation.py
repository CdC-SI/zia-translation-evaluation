"""Regression tests for validate_error_evidence() in evaluation.py.

These guard the reliability boundary established in this session: an LLM
judge may make a subjective quality assessment, but it must never be
allowed to invent the evidence (a target_substring quote) that assessment
is based on. Covers: empty documents, source-image captions, fabricated
quotations, and legitimate omissions.
"""

from src.pipeline.evaluation import validate_error_evidence
from src.pipeline.schemas import (
    Comparison,
    Dimension,
    ErrorLocation,
    ErrorType,
    Metadata,
    ParsedPageReport,
    RootCause,
    Segment,
    Severity,
    TranslationError,
)


def _metadata() -> Metadata:
    return Metadata(
        source_language="en",
        target_language="fr",
        translation_word_count=0,
        judge_model="test-model",
        prompt_hash="abc123",
        temperature=0.0,
    )


def _error(
    *,
    error_id: str,
    error_type: ErrorType,
    source_substring: str,
    target_substring: str,
) -> TranslationError:
    return TranslationError(
        error_id=error_id,
        evidence=f"original: «{source_substring}» -> translation: «{target_substring}»",
        justification="test justification",
        dimension=Dimension.ACC,
        type=error_type,
        severity=Severity.MAJOR,
        location=ErrorLocation(
            source_substring=source_substring, target_substring=target_substring
        ),
        root_cause=RootCause.TRANSLATION_MODEL,
    )


def _report(errors: list[TranslationError]) -> ParsedPageReport:
    return ParsedPageReport(
        document_id="doc_p1",
        page=1,
        segments=[
            Segment(
                segment_id="image_1",
                comparison=Comparison(original="Black and white photograph", final_translation=""),
                errors=errors,
            )
        ],
        metadata=_metadata(),
        summary=None,
    )


def test_fabricated_untranslated_error_on_empty_document_is_dropped():
    """The exact bug observed in production: an empty translated page, but
    the judge reports an UNTRANSLATED error quoting text identical to the
    source as if it were found in the (empty) translation.
    """
    report = _report([
        _error(
            error_id="E01",
            error_type=ErrorType.UNTRANSLATED,
            source_substring="Black and white photograph",
            target_substring="Black and white photograph",
        )
    ])
    validated = validate_error_evidence(report, translated_text="")
    assert validated.segments[0].errors == []


def test_legitimate_omission_on_empty_document_is_kept():
    """An OMISSION error with an empty target_substring is the expected,
    legitimate shape for that error type and must survive validation even
    though the translated document is empty.
    """
    report = _report([
        _error(
            error_id="E01",
            error_type=ErrorType.OMISSION,
            source_substring="Black and white photograph",
            target_substring="",
        )
    ])
    validated = validate_error_evidence(report, translated_text="")
    assert len(validated.segments[0].errors) == 1
    assert validated.segments[0].errors[0].error_id == "E01"


def test_fabricated_quotation_in_nonempty_document_is_dropped():
    """A target_substring that is not a substring of the actual translated
    text is fabricated evidence, even when the document itself is not
    empty.
    """
    report = _report([
        _error(
            error_id="E01",
            error_type=ErrorType.MISTRANSLATION,
            source_substring="Kündigungsfrist",
            target_substring="ce texte n'existe pas dans la traduction",
        )
    ])
    validated = validate_error_evidence(
        report, translated_text="Voici la traduction réelle du document."
    )
    assert validated.segments[0].errors == []


def test_legitimate_error_with_verifiable_quote_is_kept():
    """A target_substring that genuinely appears in the translated text is
    real evidence and must be preserved.
    """
    report = _report([
        _error(
            error_id="E01",
            error_type=ErrorType.MISTRANSLATION,
            source_substring="Kündigungsfrist",
            target_substring="délai de résiliation",
        )
    ])
    validated = validate_error_evidence(
        report, translated_text="Le délai de résiliation est de trois mois."
    )
    assert len(validated.segments[0].errors) == 1
    assert validated.segments[0].errors[0].error_id == "E01"


def test_mixed_real_and_fabricated_errors_only_fabricated_dropped():
    """A page with both a legitimate error and a fabricated one must keep
    only the legitimate one.
    """
    report = _report([
        _error(
            error_id="E01",
            error_type=ErrorType.MISTRANSLATION,
            source_substring="Kündigungsfrist",
            target_substring="délai de résiliation",
        ),
        _error(
            error_id="E02",
            error_type=ErrorType.ADDITION,
            source_substring="",
            target_substring="phrase inventée qui n'existe pas",
        ),
    ])
    validated = validate_error_evidence(
        report, translated_text="Le délai de résiliation est de trois mois."
    )
    remaining_ids = [e.error_id for e in validated.segments[0].errors]
    assert remaining_ids == ["E01"]
