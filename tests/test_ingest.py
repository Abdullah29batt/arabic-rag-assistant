import logging

import pytest
from pypdf import PdfWriter

from src.ingest import chunk_directory, split_text
from src.loaders import load


def test_chunks_carry_metadata(settings):
    chunks = {(c.source, c.position): c for c in chunk_directory(settings)}
    article = chunks["law.txt", 0]
    assert article.section == "الفصل الثاني: حقوق الشخص المعني بالبيانات > مادة ( ٧ )"
    assert (article.language, article.page) == ("ar", 1)
    assert "اثنتين وسبعين" in article.text
    consent = next(c for c in chunks.values() if c.section == "Consent")
    assert (consent.page, consent.language) == (2, "en")


def test_injected_passage_is_flagged(settings):
    assert [c.section for c in chunk_directory(settings) if c.flagged] == ["Contact"]


def test_split_respects_size_and_reports_overlap():
    text = " ".join(f"Sentence number {i} has a few words." for i in range(60))
    chunks = split_text(text, 300, 60)
    assert len(chunks) > 3 and all(len(c) <= 300 for c, _ in chunks)
    for (prev, _), (cur, carried) in zip(chunks, chunks[1:], strict=False):
        assert carried > 0 and prev.endswith(cur[:carried].strip())
    # Dropping the overlaps gives back every sentence exactly once.
    joined = " ".join(c[n:].replace("\n", " ") for c, n in chunks)
    assert joined == text


def test_split_handles_text_without_punctuation():
    chunks = split_text("كلمة " * 500, 200, 40)
    assert all(0 < len(c) <= 200 for c, _ in chunks)


def test_inline_article_reference_is_not_a_heading(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("Article 5\nPrinciples\nProcessing under\nArticle 6(1) applies to everyone here.", encoding="utf-8")
    assert [b.section for b in load(f)] == ["Article 5: Principles"]


def test_html_uses_article_and_ignores_menus(tmp_path):
    f = tmp_path / "a.html"
    body = "Safety matters in every hospital. " * 15
    f.write_text(f"<h1>Patient safety</h1><nav>Menu</nav><article><h2>Key facts</h2><p>{body}</p></article>"
                 "<footer>Cookies</footer>", encoding="utf-8")
    (block,) = load(f)
    assert block.section == "Patient safety > Key facts"
    assert "Menu" not in block.text and "Cookies" not in block.text


def test_scanned_pdf_warns(tmp_path, caplog):
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.write(tmp_path / "scan.pdf")
    with caplog.at_level(logging.WARNING):
        assert load(tmp_path / "scan.pdf") == []
    assert "Run OCR" in caplog.text


def test_empty_folder_gives_a_helpful_error(settings, tmp_path):
    with pytest.raises(SystemExit, match="fetch_docs"):
        chunk_directory(settings.model_copy(update={"docs_dir": tmp_path / "none"}))
