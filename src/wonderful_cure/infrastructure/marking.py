"""Native sentence-level markup for DOCX and PDF documents."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from wonderful_cure.domain.models import Document, SentenceInterpretation
from wonderful_cure.errors import ReportError

LEVEL_COLORS: dict[str, str] = {
    "no_signs": "C8E6C9",
    "unlikely": "DCEDC8",
    "medium": "FFF59D",
    "likely": "FFCC80",
    "very_likely": "EF9A9A",
}
INSUFFICIENT_COLOR = "E0E0E0"

LEVEL_COLOR_NAMES: dict[str, str] = {
    "no_signs": "зелёный",
    "unlikely": "светло-зелёный",
    "medium": "жёлтый",
    "likely": "оранжевый",
    "very_likely": "красный",
    "insufficient_tokens": "серый",
}

_MARKED_FORMATS = {"docx", "pdf"}


def color_for(interpretation: SentenceInterpretation) -> str:
    if interpretation.status != "scored" or interpretation.primary_level_key is None:
        return INSUFFICIENT_COLOR
    return LEVEL_COLORS.get(interpretation.primary_level_key, INSUFFICIENT_COLOR)


def marked_legend() -> str:
    return (
        "Легенда разметки: "
        "зелёный — признаки ИИ не выражены; "
        "светло-зелёный — маловероятно ИИ; "
        "жёлтый — средневероятно; "
        "оранжевый — вероятно ИИ; "
        "красный — наиболее вероятно ИИ; "
        "серый — недостаточно токенов. "
        "Эмпирическая эвристика, не доказательство авторства."
    )


def validate_marked_output(source: Path, output: Path, document_format: str) -> None:
    if document_format not in _MARKED_FORMATS:
        raise ReportError(
            "нативная разметка текста поддерживается только для DOCX и PDF; "
            "TXT не сохраняет исходное форматирование. Используйте --json-out или --png-out."
        )
    expected_suffix = f".{document_format}"
    if output.suffix.lower() != expected_suffix:
        raise ReportError(
            f"для формата {document_format.upper()} путь --marked-out должен оканчиваться на "
            f"{expected_suffix}"
        )
    if source.resolve() == output.resolve():
        raise ReportError("путь --marked-out должен отличаться от исходного файла")


def write_marked_document(
    source: Path,
    output: Path,
    document: Document,
    interpretations: tuple[SentenceInterpretation, ...],
) -> tuple[str, ...]:
    if document.format == "docx":
        from wonderful_cure.infrastructure.docx_marker import write_marked_docx

        return write_marked_docx(source, output, document, interpretations)
    if document.format == "pdf":
        from wonderful_cure.infrastructure.pdf_marker import write_marked_pdf

        return write_marked_pdf(source, output, document, interpretations)
    raise ReportError(f"формат {document.format!r} не поддерживает нативную разметку")


def normalize_with_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize text like ``UnicodeTextNormalizer`` and map chars to raw spans."""

    items: list[tuple[str, int, int]] = []
    index = 0
    while index < len(text):
        end = index + 1
        while end < len(text) and unicodedata.combining(text[end]) != 0:
            end += 1
        cluster = unicodedata.normalize("NFC", text[index:end])
        for char in cluster:
            items.append((char, index, end))
        index = end

    normalized: list[tuple[str, int, int]] = []
    index = 0
    while index < len(items):
        char, start, end = items[index]
        if char == "\r":
            if index + 1 < len(items) and items[index + 1][0] == "\n":
                normalized.append(("\n", start, items[index + 1][2]))
                index += 2
            else:
                normalized.append(("\n", start, end))
                index += 1
        else:
            normalized.append((char, start, end))
            index += 1

    filtered: list[tuple[str, int, int]] = []
    for char, start, end in normalized:
        if char in {"\u00a0", "\u202f"}:
            char = " "
        if char in {"\n", "\t"} or not unicodedata.category(char).startswith("C"):
            filtered.append((char, start, end))

    lines: list[tuple[str, int, int]] = []
    current: list[tuple[str, int, int]] = []
    for item in filtered:
        if item[0] == "\n":
            lines.extend(_strip_items(current))
            lines.append(item)
            current = []
        else:
            current.append(item)
    lines.extend(_strip_items(current))

    collapsed: list[tuple[str, int, int]] = []
    index = 0
    while index < len(lines):
        if lines[index][0] in {" ", "\t"}:
            end = index + 1
            while end < len(lines) and lines[end][0] in {" ", "\t"}:
                end += 1
            collapsed.append((" ", lines[index][1], lines[end - 1][2]))
            index = end
        else:
            collapsed.append(lines[index])
            index += 1

    newlines_collapsed: list[tuple[str, int, int]] = []
    index = 0
    while index < len(collapsed):
        if collapsed[index][0] == "\n":
            end = index + 1
            while end < len(collapsed) and collapsed[end][0] == "\n":
                end += 1
            if end - index > 2:
                newlines_collapsed.append(collapsed[index])
                newlines_collapsed.append(("\n", collapsed[end - 1][1], collapsed[end - 1][2]))
            else:
                newlines_collapsed.extend(collapsed[index:end])
            index = end
        else:
            newlines_collapsed.append(collapsed[index])
            index += 1

    final = _strip_items(newlines_collapsed)
    return (
        "".join(char for char, _, _ in final),
        [(start, end) for _, start, end in final],
    )


def _strip_items(items: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    start = 0
    end = len(items)
    while start < end and items[start][0].isspace():
        start += 1
    while end > start and items[end - 1][0].isspace():
        end -= 1
    return items[start:end]
