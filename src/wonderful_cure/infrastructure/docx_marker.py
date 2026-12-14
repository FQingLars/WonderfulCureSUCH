"""Shade DOCX sentence fragments while preserving the original document."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docx import Document as open_docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from wonderful_cure.domain.models import Document, SentenceInterpretation
from wonderful_cure.errors import ReportError
from wonderful_cure.infrastructure.marking import color_for, normalize_with_spans
from wonderful_cure.infrastructure.readers import UnicodeTextNormalizer, _iter_docx_blocks

_Ref = tuple["_RunUnit", int] | None
_TEXT_TAGS = {qn(tag) for tag in ("w:t", "w:tab", "w:br", "w:cr", "w:noBreakHyphen", "w:ptab")}


@dataclass(slots=True)
class _RunUnit:
    element: Any
    text: str
    colors: list[str | None] = field(default_factory=list)


@dataclass(slots=True)
class _Part:
    normalized: str
    spans: list[tuple[int, int]]
    raw_refs: list[_Ref]
    start: int = 0
    end: int = 0


def _trim(text: str, refs: list[_Ref]) -> tuple[str, list[_Ref]]:
    if not text.strip():
        return "", []
    start = len(text) - len(text.lstrip())
    end = len(text.rstrip())
    return text[start:end], refs[start:end]


class _DocxBuilder:
    def __init__(self) -> None:
        self._normalizer = UnicodeTextNormalizer()
        self._units: dict[int, _RunUnit] = {}
        self._ordered_units: list[_RunUnit] = []
        self._parts: list[_Part] = []
        self.warnings: list[str] = []

    def _unit_for(self, run: Any) -> _RunUnit:
        key = id(run)
        unit = self._units.get(key)
        if unit is None:
            text = str(run.text)
            unit = _RunUnit(run, text, [None] * len(text))
            self._units[key] = unit
            self._ordered_units.append(unit)
        return unit

    def _paragraph_raw(self, paragraph: Any) -> tuple[str, list[_Ref]]:
        runs = paragraph._p.xpath("./w:r | ./w:hyperlink//w:r")
        chunks: list[str] = []
        refs: list[_Ref] = []
        for run in runs:
            unit = self._unit_for(run)
            chunks.append(unit.text)
            refs.extend((unit, offset) for offset in range(len(unit.text)))
        raw = "".join(chunks)
        if raw != paragraph.text:
            raise ReportError("DOCX: не удалось сопоставить текст абзаца с XML-разметкой")
        return raw, refs

    def _cell_part(self, cell: Any) -> tuple[str, list[_Ref]] | None:
        chunks: list[str] = []
        refs: list[_Ref] = []
        for index, paragraph in enumerate(cell.paragraphs):
            if index:
                chunks.append("\n")
                refs.append(None)
            text, paragraph_refs = self._paragraph_raw(paragraph)
            chunks.append(text)
            refs.extend(paragraph_refs)
        raw = "".join(chunks)
        if raw != cell.text:
            raise ReportError("DOCX: не удалось сопоставить текст ячейки с XML-разметкой")
        raw, refs = _trim(raw, refs)
        if not raw:
            return None
        return raw, refs

    def _add_part(self, raw: str, refs: list[_Ref]) -> None:
        normalized, spans = normalize_with_spans(raw)
        if normalized != self._normalizer.normalize(raw):
            raise ReportError("DOCX: внутренняя ошибка нормализации фрагмента")
        if not normalized:
            return
        if len(spans) != len(normalized) or len(refs) != len(raw):
            raise ReportError("DOCX: внутренняя ошибка отображения смещений")
        self._parts.append(_Part(normalized, spans, refs))

    def build(self, document: Any) -> None:
        for block in _iter_docx_blocks(document):
            if isinstance(block, Paragraph):
                raw, refs = self._paragraph_raw(block)
                raw, refs = _trim(raw, refs)
                if raw:
                    self._add_part(raw, refs)
            elif isinstance(block, Table):
                for row in block.rows:
                    cell_parts: list[tuple[str, list[_Ref]]] = []
                    for cell in row.cells:
                        cell_part = self._cell_part(cell)
                        if cell_part is not None:
                            cell_parts.append(cell_part)
                    if not cell_parts:
                        continue
                    row_chunks: list[str] = []
                    row_refs: list[_Ref] = []
                    for index, (text, cell_refs) in enumerate(cell_parts):
                        if index:
                            row_chunks.append(" | ")
                            row_refs.extend([None] * len(" | "))
                        row_chunks.append(text)
                        row_refs.extend(cell_refs)
                    self._add_part("".join(row_chunks), row_refs)

    def verify(self, document: Document) -> None:
        if not self._parts:
            raise ReportError("DOCX: не найдено текста для разметки")
        offset = 0
        for index, part in enumerate(self._parts):
            if index:
                offset += 2
            part.start = offset
            offset += len(part.normalized)
            part.end = offset
        if "\n\n".join(part.normalized for part in self._parts) != document.text:
            raise ReportError("DOCX: нормализованный текст не совпадает с текстом документа")

    def apply(self, interpretations: tuple[SentenceInterpretation, ...]) -> None:
        for interpretation in interpretations:
            color = color_for(interpretation)
            for part in self._parts:
                start = max(part.start, interpretation.start)
                end = min(part.end, interpretation.end)
                if start >= end:
                    continue
                for local in range(start - part.start, end - part.start):
                    raw_start, raw_end = part.spans[local]
                    for raw_index in range(raw_start, raw_end):
                        ref = part.raw_refs[raw_index]
                        if ref is not None:
                            unit, offset = ref
                            unit.colors[offset] = color

    def apply_runs(self) -> None:
        for unit in self._ordered_units:
            self._paint_unit(unit)

    def _paint_unit(self, unit: _RunUnit) -> None:
        colors = unit.colors
        if not any(colors):
            return
        non_none = [color for color in colors if color is not None]
        if len(non_none) == len(colors) and len(set(non_none)) == 1:
            _set_shading(unit.element, non_none[0])
            return
        if _is_simple_text_run(unit.element, unit.text):
            _split_simple_run(unit.element, colors)
            return
        self.warnings.append("DOCX: пропущен фрагмент со сложным форматированием")


def _is_simple_text_run(run: Any, text: str) -> bool:
    text_children = [child for child in run if child.tag in _TEXT_TAGS]
    if len(text_children) != 1 or text_children[0].tag != qn("w:t"):
        return False
    return str(text_children[0].text or "") == text


def _split_simple_run(run: Any, colors: list[str | None]) -> None:
    segments: list[tuple[str, str | None]] = []
    start = 0
    for index in range(1, len(colors) + 1):
        if index == len(colors) or colors[index] != colors[start]:
            segments.append(("".join(str(run.text)[start:index]), colors[start]))
            start = index
    parent = run.getparent()
    position = parent.index(run)
    for offset, (text, color) in enumerate(segments):
        copied = deepcopy(run)
        text_element = next(child for child in copied if child.tag == qn("w:t"))
        text_element.text = text
        if text[:1].isspace() or text[-1:].isspace():
            text_element.set(qn("xml:space"), "preserve")
        if color is not None:
            _set_shading(copied, color)
        parent.insert(position + offset, copied)
    parent.remove(run)


def _set_shading(run: Any, color: str) -> None:
    rpr = run.find(qn("w:rPr"))
    if rpr is None:
        rpr = OxmlElement("w:rPr")
        run.insert(0, rpr)
    for existing in rpr.findall(qn("w:shd")):
        rpr.remove(existing)
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), color)
    rpr.append(shading)


def write_marked_docx(
    source: Path,
    output: Path,
    document: Document,
    interpretations: tuple[SentenceInterpretation, ...],
) -> tuple[str, ...]:
    try:
        doc = open_docx(str(source))
    except Exception as exc:
        raise ReportError(f"DOCX: не удалось открыть файл: {exc}") from exc
    builder = _DocxBuilder()
    try:
        builder.build(doc)
        builder.verify(document)
        builder.apply(interpretations)
        builder.apply_runs()
        output.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output))
    except ReportError:
        raise
    except Exception as exc:
        raise ReportError(f"DOCX: не удалось сохранить разметку: {exc}") from exc
    return tuple(dict.fromkeys(builder.warnings))
