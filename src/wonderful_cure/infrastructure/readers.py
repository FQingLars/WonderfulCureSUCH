"""File readers, text normalization and sentence segmentation."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import pdfplumber
from charset_normalizer import from_bytes
from docx import Document as open_docx
from docx.document import Document as DocxDocumentType
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from razdel import sentenize

from wonderful_cure.application.ports import DocumentReader, LoadedText
from wonderful_cure.domain.models import Sentence
from wonderful_cure.errors import (
    DocumentReadError,
    SegmentationError,
    UnsupportedDocumentFormatError,
)

logger = logging.getLogger(__name__)

_CYRILLIC_ENCODINGS = ("utf_8", "cp1251", "cp866", "mac_cyrillic", "koi8_r")


def _decode_text(data: bytes, path: Path) -> tuple[str, tuple[str, ...]]:
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding), ()
        except UnicodeDecodeError:
            continue

    match = from_bytes(data, cp_isolation=list(_CYRILLIC_ENCODINGS)).best()
    if match is None:
        match = from_bytes(data).best()
    if match is None:
        raise DocumentReadError(f"не удалось определить кодировку файла {path}")
    logger.info("Кодировка %s определена как %s", path, match.encoding)
    return str(match), (f"кодировка определена как {match.encoding}",)


class TxtReader:
    def read(self, path: Path) -> LoadedText:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise DocumentReadError(f"не удалось прочитать {path}: {exc}") from exc
        text, warnings = _decode_text(data, path)
        return LoadedText(text=text, source=str(path), format="txt", warnings=warnings)


def _iter_docx_blocks(document: DocxDocumentType) -> Iterator[Paragraph | Table]:
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


class DocxReader:
    def read(self, path: Path) -> LoadedText:
        try:
            document = open_docx(str(path))
        except Exception as exc:  # python-docx raises several unrelated types
            raise DocumentReadError(f"не удалось прочитать DOCX {path}: {exc}") from exc

        parts: list[str] = []
        for block in _iter_docx_blocks(document):
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if text:
                    parts.append(text)
                continue

            for row in block.rows:
                cells = [cell.text.strip() for cell in row.cells]
                non_empty = [cell for cell in cells if cell]
                if non_empty:
                    parts.append(" | ".join(non_empty))

        text = "\n\n".join(parts)
        warnings = () if text.strip() else ("DOCX не содержит извлекаемого текста",)
        return LoadedText(text=text, source=str(path), format="docx", warnings=warnings)


class PdfReader:
    def read(self, path: Path) -> LoadedText:
        pages: list[str] = []
        warnings: list[str] = []
        try:
            with pdfplumber.open(str(path)) as pdf:
                for page_number, page in enumerate(pdf.pages, start=1):
                    page_text = page.extract_text() or ""
                    if not page_text.strip():
                        warnings.append(f"PDF, страница {page_number}: текст не извлечён")
                    else:
                        pages.append(page_text)
        except Exception as exc:  # pdfminer/pdfplumber raise many exception types
            raise DocumentReadError(f"не удалось прочитать PDF {path}: {exc}") from exc

        text = "\n\n".join(pages)
        if len(text.strip()) < 50:
            warnings.append("PDF: извлечено подозрительно мало текста (возможен скан без OCR)")
        return LoadedText(text=text, source=str(path), format="pdf", warnings=tuple(warnings))


class CompositeDocumentReader:
    """Dispatch by suffix; unsupported suffixes fail before any model work."""

    def __init__(self) -> None:
        self._readers: dict[str, DocumentReader] = {
            ".txt": TxtReader(),
            ".docx": DocxReader(),
            ".pdf": PdfReader(),
        }

    def read(self, path: Path) -> LoadedText:
        if not path.exists():
            raise DocumentReadError(f"файл не найден: {path}")
        if not path.is_file():
            raise DocumentReadError(f"это не файл: {path}")

        reader = self._readers.get(path.suffix.lower())
        if reader is None:
            supported = ", ".join(sorted(self._readers))
            suffix = path.suffix or "<без расширения>"
            raise UnsupportedDocumentFormatError(
                f"формат {suffix} не поддерживается; доступно: {supported}"
            )
        return reader.read(path)


class UnicodeTextNormalizer:
    """Normalize unicode, line endings and whitespace without changing sentence order."""

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\u00a0", " ").replace("\u202f", " ")
        text = "".join(
            char
            for char in text
            if char in "\n\t" or not unicodedata.category(char).startswith("C")
        )
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


class RazdelSentenceSegmenter:
    def segment(self, text: str) -> tuple[Sentence, ...]:
        if not text.strip():
            raise SegmentationError("текст не содержит предложений")

        try:
            items = list(sentenize(text))
        except Exception as exc:
            raise SegmentationError(f"не удалось разбить текст на предложения: {exc}") from exc

        sentences = tuple(
            Sentence(
                index=index,
                start=int(item.start),
                end=int(item.stop),
                text=item.text,
            )
            for index, item in enumerate(items)
        )
        if not sentences:
            raise SegmentationError("сегментатор не нашёл ни одного предложения")
        return sentences
