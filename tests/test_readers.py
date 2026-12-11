from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document as create_docx

from wonderful_cure.errors import (
    DocumentReadError,
    SegmentationError,
    UnsupportedDocumentFormatError,
)
from wonderful_cure.infrastructure.readers import (
    CompositeDocumentReader,
    DocxReader,
    PdfReader,
    RazdelSentenceSegmenter,
    TxtReader,
    UnicodeTextNormalizer,
)


def _write_minimal_pdf(path: Path, text: str) -> None:
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode()
    output += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(output))


def test_txt_reader_reads_utf8_with_bom(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_bytes("\ufeffПривет, мир!".encode())

    loaded = TxtReader().read(path)

    assert loaded.text == "Привет, мир!"
    assert loaded.source == str(path)
    assert loaded.format == "txt"
    assert loaded.warnings == ()


def test_txt_reader_falls_back_to_detected_encoding(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_bytes("Привет, мир!".encode("cp1251"))

    loaded = TxtReader().read(path)

    assert loaded.text == "Привет, мир!"
    assert len(loaded.warnings) == 1
    assert "кодировка" in loaded.warnings[0]


def test_docx_reader_extracts_paragraphs_and_table_rows(tmp_path: Path) -> None:
    path = tmp_path / "sample.docx"
    document = create_docx()
    document.add_paragraph("Первый абзац")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Ячейка 1"
    table.cell(0, 1).text = "Ячейка 2"
    document.add_paragraph("Последний абзац")
    document.save(path)

    loaded = DocxReader().read(path)

    assert "Первый абзац" in loaded.text
    assert "Ячейка 1 | Ячейка 2" in loaded.text
    assert "Последний абзац" in loaded.text
    assert loaded.text.index("Первый абзац") < loaded.text.index("Ячейка 1")
    assert loaded.text.index("Ячейка 1") < loaded.text.index("Последний абзац")


def test_pdf_reader_extracts_text(tmp_path: Path) -> None:
    path = tmp_path / "sample.pdf"
    _write_minimal_pdf(path, "Hello PDF")

    loaded = PdfReader().read(path)

    assert "Hello PDF" in loaded.text
    assert loaded.format == "pdf"


def test_pdf_reader_wraps_invalid_file_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a pdf")

    with pytest.raises(DocumentReadError, match="PDF"):
        PdfReader().read(path)


def test_composite_reader_dispatches_and_rejects_unknown_suffix(tmp_path: Path) -> None:
    text_path = tmp_path / "sample.txt"
    text_path.write_text("Привет", encoding="utf-8")
    markdown_path = tmp_path / "sample.md"
    markdown_path.write_text("# Заголовок", encoding="utf-8")

    reader = CompositeDocumentReader()

    assert reader.read(text_path).format == "txt"
    with pytest.raises(UnsupportedDocumentFormatError, match="не поддерживается"):
        reader.read(markdown_path)


def test_composite_reader_fails_fast_on_missing_path(tmp_path: Path) -> None:
    reader = CompositeDocumentReader()

    with pytest.raises(DocumentReadError, match="не найден"):
        reader.read(tmp_path / "missing.txt")


def test_normalizer_cleans_unicode_and_whitespace() -> None:
    raw = " \u00a0Привет  мир\r\n\r\n\r\nмир\u0000!  "

    normalized = UnicodeTextNormalizer().normalize(raw)

    assert normalized == "Привет мир\n\nмир!"


def test_segmenter_returns_offsets_into_source_text() -> None:
    text = "Первое предложение. Второе предложение!"

    sentences = RazdelSentenceSegmenter().segment(text)

    assert len(sentences) == 2
    for sentence in sentences:
        assert text[sentence.start : sentence.end] == sentence.text


def test_segmenter_rejects_text_without_sentences() -> None:
    with pytest.raises(SegmentationError, match="предложен"):
        RazdelSentenceSegmenter().segment("   ")
