"""Application ports: the contracts the domain and use case depend on."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from wonderful_cure.domain.models import (
    AnalysisReport,
    Document,
    MetricResult,
    ScoredDocument,
    Sentence,
)


@dataclass(frozen=True, slots=True)
class LoadedText:
    text: str
    source: str
    format: str
    warnings: tuple[str, ...] = ()


class DocumentReader(Protocol):
    def read(self, path: Path) -> LoadedText: ...


class TextNormalizer(Protocol):
    def normalize(self, text: str) -> str: ...


class SentenceSegmenter(Protocol):
    def segment(self, text: str) -> tuple[Sentence, ...]: ...


class TokenScorer(Protocol):
    def score(self, document: Document) -> ScoredDocument: ...


class Metric(Protocol):
    name: str

    def compute(self, scored: ScoredDocument) -> MetricResult: ...


class ReportWriter(Protocol):
    def render(self, report: AnalysisReport) -> str: ...
