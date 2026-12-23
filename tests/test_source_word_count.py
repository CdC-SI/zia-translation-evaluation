import fitz

from src.pipeline import evaluation


def _scanned_pdf_with_page_number(path):
    doc = fitz.open()
    page = doc.new_page()
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 10, 10), False)
    pixmap.clear_with(200)
    page.insert_image(fitz.Rect(50, 50, 300, 300), pixmap=pixmap)
    page.insert_text((300, 800), "1")
    doc.save(path)
    doc.close()


def test_failed_ocr_discards_partial_text_layer(tmp_path, monkeypatch):
    pdf = tmp_path / "scan.pdf"
    _scanned_pdf_with_page_number(pdf)
    monkeypatch.setattr(evaluation, "_ocr_fallback_word_count", lambda page, dpi: None)

    [(_, _, source_word_count)] = evaluation.render_original_pages(pdf, dpi=36)

    assert source_word_count is None


def test_successful_ocr_keeps_larger_count(tmp_path, monkeypatch):
    pdf = tmp_path / "scan.pdf"
    _scanned_pdf_with_page_number(pdf)
    monkeypatch.setattr(evaluation, "_ocr_fallback_word_count", lambda page, dpi: 250)

    [(_, _, source_word_count)] = evaluation.render_original_pages(pdf, dpi=36)

    assert source_word_count == 250
