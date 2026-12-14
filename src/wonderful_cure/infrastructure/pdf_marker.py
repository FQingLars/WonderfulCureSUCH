"""Add native highlight annotations to PDF sentences without rebuilding pages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber
from pypdf import PdfWriter
from pypdf.annotations import Highlight
from pypdf.generic import ArrayObject, FloatObject, NameObject, TextStringObject

from wonderful_cure.domain.models import Document, SentenceInterpretation
from wonderful_cure.errors import ReportError
from wonderful_cure.infrastructure.marking import color_for, normalize_with_spans
from wonderful_cure.infrastructure.readers import UnicodeTextNormalizer


@dataclass(slots=True)
class _CharBox:
    x0: float
    x1: float
    top: float
    bottom: float
    line: int


@dataclass(slots=True)
class _PagePart:
    page_index: int
    height: float
    normalized: str
    spans: list[tuple[int, int]]
    boxes: list[_CharBox | None]
    start: int = 0
    end: int = 0


def _build_page_boxes(lines: list[dict[str, Any]], page_text: str) -> list[_CharBox | None] | None:
    boxes: list[_CharBox | None] = []
    try:
        for line_index, line in enumerate(lines):
            if line_index:
                boxes.append(None)
            line_text = str(line.get("text", ""))
            line_boxes: list[_CharBox | None] = [None] * len(line_text)
            cursor = 0
            for char in line.get("chars", []):
                char_text = str(char.get("text", ""))
                if not char_text:
                    continue
                position = line_text.find(char_text, cursor)
                if position < 0:
                    continue
                box = _CharBox(
                    x0=float(char.get("x0", 0.0)),
                    x1=float(char.get("x1", 0.0)),
                    top=float(char.get("top", 0.0)),
                    bottom=float(char.get("bottom", 0.0)),
                    line=line_index,
                )
                for offset in range(len(char_text)):
                    if position + offset < len(line_boxes):
                        line_boxes[position + offset] = box
                cursor = position + len(char_text)
            boxes.extend(line_boxes)
    except (KeyError, TypeError, ValueError):
        return None
    return boxes if len(boxes) == len(page_text) else None


def _build_parts(source: Path) -> tuple[list[_PagePart], list[str]]:
    warnings: list[str] = []
    parts: list[_PagePart] = []
    normalizer = UnicodeTextNormalizer()
    with pdfplumber.open(str(source)) as pdf:
        for page_index, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ""
            if not page_text.strip():
                continue
            normalized, spans = normalize_with_spans(page_text)
            if normalized != normalizer.normalize(page_text):
                raise ReportError("PDF: внутренняя ошибка нормализации страницы")
            lines = page.extract_text_lines()
            joined = "\n".join(str(line.get("text", "")) for line in lines)
            boxes = None if joined != page_text else _build_page_boxes(lines, page_text)
            if boxes is None:
                warnings.append(
                    f"PDF, страница {page_index + 1}: не удалось сопоставить координаты, "
                    "разметка страницы пропущена"
                )
                boxes = [None] * len(page_text)
            parts.append(
                _PagePart(
                    page_index=page_index,
                    height=float(page.height),
                    normalized=normalized,
                    spans=spans,
                    boxes=boxes,
                )
            )
    return parts, warnings


def _assign_offsets(parts: list[_PagePart], document: Document) -> None:
    offset = 0
    for index, part in enumerate(parts):
        if index:
            offset += 2
        part.start = offset
        offset += len(part.normalized)
        part.end = offset
    if "\n\n".join(part.normalized for part in parts) != document.text:
        raise ReportError("PDF: нормализованный текст не совпадает с текстом документа")


def _contents(interpretation: SentenceInterpretation) -> str:
    if interpretation.status == "scored" and interpretation.score is not None:
        label = interpretation.primary_level_label or interpretation.primary_level_key or ""
        return f"AI-похожесть {interpretation.score:.2f} — {label} (эмпирическая эвристика)"
    return "Недостаточно токенов для эмпирической оценки"


def write_marked_pdf(
    source: Path,
    output: Path,
    document: Document,
    interpretations: tuple[SentenceInterpretation, ...],
) -> tuple[str, ...]:
    parts, warnings = _build_parts(source)
    if not parts:
        raise ReportError("PDF: не найдено текста для разметки")
    _assign_offsets(parts, document)

    try:
        writer = PdfWriter(clone_from=str(source))
    except Exception as exc:
        raise ReportError(f"PDF: не удалось открыть файл: {exc}") from exc

    try:
        for interpretation in interpretations:
            color = color_for(interpretation)
            contents = _contents(interpretation)
            matched = False
            for part in parts:
                start = max(part.start, interpretation.start)
                end = min(part.end, interpretation.end)
                if start >= end:
                    continue
                groups: dict[int, list[_CharBox]] = {}
                for local in range(start - part.start, end - part.start):
                    raw_start, raw_end = part.spans[local]
                    for raw_index in range(raw_start, raw_end):
                        if raw_index >= len(part.boxes):
                            continue
                        box = part.boxes[raw_index]
                        if box is not None:
                            groups.setdefault(box.line, []).append(box)
                for boxes in groups.values():
                    x0 = min(box.x0 for box in boxes)
                    x1 = max(box.x1 for box in boxes)
                    top = min(box.top for box in boxes)
                    bottom = max(box.bottom for box in boxes)
                    if x1 <= x0 or bottom <= top:
                        continue
                    matched = True
                    upper = part.height - top
                    lower = part.height - bottom
                    rect = (x0, lower, x1, upper)
                    quad_points = ArrayObject(
                        [
                            FloatObject(x0),
                            FloatObject(upper),
                            FloatObject(x1),
                            FloatObject(upper),
                            FloatObject(x0),
                            FloatObject(lower),
                            FloatObject(x1),
                            FloatObject(lower),
                        ]
                    )
                    annotation = Highlight(
                        rect=rect,
                        quad_points=quad_points,
                        highlight_color=color,
                        printing=True,
                    )
                    annotation[NameObject("/Contents")] = TextStringObject(contents)
                    writer.add_annotation(part.page_index, annotation)
            if not matched:
                warnings.append(
                    f"PDF: предложение {interpretation.index + 1} не удалось сопоставить "
                    "с координатами; пропущено"
                )

        output.parent.mkdir(parents=True, exist_ok=True)
        writer.write(str(output))
    except ReportError:
        raise
    except Exception as exc:
        raise ReportError(f"PDF: не удалось сохранить разметку: {exc}") from exc
    finally:
        writer.close()
    return tuple(dict.fromkeys(warnings))
