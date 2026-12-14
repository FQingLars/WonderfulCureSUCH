"""Use case: read a document, score it once, compute all metrics, build a report."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from wonderful_cure import __version__
from wonderful_cure.application.ports import (
    DocumentReader,
    Metric,
    SentenceSegmenter,
    TextNormalizer,
    TokenScorer,
)
from wonderful_cure.domain.metrics import sentence_stats
from wonderful_cure.domain.models import (
    AnalysisReport,
    Document,
    DocumentInfo,
    ScoredDocument,
)
from wonderful_cure.errors import EmptyDocumentError


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """Report plus the scored document needed for native sentence markup."""

    report: AnalysisReport
    scored: ScoredDocument


class AnalyzeDocument:
    def __init__(
        self,
        reader: DocumentReader,
        normalizer: TextNormalizer,
        segmenter: SentenceSegmenter,
        scorer: TokenScorer,
        metrics: Sequence[Metric],
        *,
        schema_version: int = 1,
    ) -> None:
        if not metrics:
            raise ValueError("at least one metric is required")
        self._reader = reader
        self._normalizer = normalizer
        self._segmenter = segmenter
        self._scorer = scorer
        self._metrics = tuple(metrics)
        self._schema_version = schema_version

    def __call__(self, path: Path) -> AnalysisReport:
        return self.run(path).report

    def run(self, path: Path) -> AnalysisResult:
        loaded = self._reader.read(path)
        text = self._normalizer.normalize(loaded.text)
        if not text.strip():
            raise EmptyDocumentError(f"документ пуст: {path}")

        sentences = self._segmenter.segment(text)
        if not sentences:
            raise EmptyDocumentError(f"не удалось выделить предложения: {path}")

        document = Document(
            text=text,
            sentences=sentences,
            source=loaded.source,
            format=loaded.format,
        )
        scored = self._scorer.score(document)
        metric_results = tuple(metric.compute(scored) for metric in self._metrics)
        stats = sentence_stats(scored, min_tokens=1)
        warnings = tuple(dict.fromkeys((*loaded.warnings, *scored.warnings)))

        report = AnalysisReport(
            schema_version=self._schema_version,
            tool_version=__version__,
            document=DocumentInfo(
                source=document.source,
                format=document.format,
                characters=len(document.text),
                sentences=len(document.sentences),
            ),
            model=scored.model,
            metrics=metric_results,
            sentence_stats=stats,
            warnings=warnings,
        )
        return AnalysisResult(report=report, scored=scored)
