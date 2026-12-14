from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfReader

from tests.test_readers import _write_minimal_pdf
from wonderful_cure.domain.models import Document, SentenceInterpretation
from wonderful_cure.errors import ReportError
from wonderful_cure.infrastructure.marking import (
    normalize_with_spans,
    validate_marked_output,
    write_marked_document,
)
from wonderful_cure.infrastructure.readers import (
    CompositeDocumentReader,
    RazdelSentenceSegmenter,
    UnicodeTextNormalizer,
)


def test_normalize_with_spans_matches_normalizer() -> None:
    raw = "  Привет\u00a0 мир\r\n\r\n\r\n  тест  "

    normalized, spans = normalize_with_spans(raw)

    assert normalized == UnicodeTextNormalizer().normalize(raw)
    assert len(spans) == len(normalized)
    for start, end in spans:
        assert 0 <= start < end <= len(raw)


def test_validate_marked_output_requires_native_format() -> None:
    with pytest.raises(ReportError, match="DOCX и PDF"):
        validate_marked_output(Path("work.txt"), Path("marked.txt"), "txt")


def test_validate_marked_output_rejects_same_or_wrong_suffix(tmp_path: Path) -> None:
    source = tmp_path / "work.docx"

    with pytest.raises(ReportError, match="отличаться"):
        validate_marked_output(source, source, "docx")
    with pytest.raises(ReportError, match="оканчиваться"):
        validate_marked_output(source, tmp_path / "marked.pdf", "docx")


def test_write_marked_pdf_adds_highlight_annotations(tmp_path: Path) -> None:
    source = tmp_path / "work.pdf"
    output = tmp_path / "marked.pdf"
    _write_minimal_pdf(source, "Hello world. This is a test.")
    loaded = CompositeDocumentReader().read(source)
    text = UnicodeTextNormalizer().normalize(loaded.text)
    sentences = RazdelSentenceSegmenter().segment(text)
    document = Document(
        text=text,
        sentences=sentences,
        source=loaded.source,
        format=loaded.format,
    )
    interpretations = tuple(
        SentenceInterpretation(
            index=sentence.index,
            start=sentence.start,
            end=sentence.end,
            token_count=2,
            method_version="empirical-ai-likeness-sentence-v1",
            status="insufficient_tokens",
        )
        for sentence in sentences
    )

    warnings = write_marked_document(source, output, document, interpretations)

    assert warnings == ()
    reader = PdfReader(str(output))
    annotations = reader.pages[0]["/Annots"]
    assert len(annotations) == len(sentences)
    for annotation in annotations:
        assert annotation.get_object()["/Subtype"] == "/Highlight"
        assert "Недостаточно токенов" in str(annotation.get_object()["/Contents"])
