from __future__ import annotations

from pathlib import Path

import pytest

from tests.factories import model_info
from wonderful_cure.application.pipeline import AnalyzeDocument
from wonderful_cure.application.ports import LoadedText
from wonderful_cure.domain.metrics import PerplexityMetric
from wonderful_cure.domain.models import (
    Document,
    MetricResult,
    ScoredDocument,
    Sentence,
    TokenScore,
)
from wonderful_cure.errors import EmptyDocumentError


class FakeReader:
    def __init__(self, loaded: LoadedText) -> None:
        self.loaded = loaded
        self.calls = 0

    def read(self, path: Path) -> LoadedText:
        self.calls += 1
        return self.loaded


class FakeNormalizer:
    def normalize(self, text: str) -> str:
        return text.strip()


class FakeSegmenter:
    def __init__(self, sentences: tuple[Sentence, ...]) -> None:
        self.sentences = sentences
        self.calls = 0

    def segment(self, text: str) -> tuple[Sentence, ...]:
        self.calls += 1
        return self.sentences


class FakeScorer:
    def __init__(self, warnings: tuple[str, ...] = ()) -> None:
        self.warnings = warnings
        self.calls = 0

    def score(self, document: Document) -> ScoredDocument:
        self.calls += 1
        tokens: list[TokenScore] = []
        token_index = 0
        for sentence in document.sentences:
            for offset in range(3):
                start = sentence.start + offset
                tokens.append(
                    TokenScore(
                        index=token_index,
                        token_id=token_index,
                        text=document.text[start : start + 1],
                        start=start,
                        end=start + 1,
                        sentence_index=sentence.index,
                        logprob=-0.5,
                        rank=1,
                        entropy=1.0,
                    )
                )
                token_index += 1
        return ScoredDocument(
            document=document,
            tokens=tuple(tokens),
            model=model_info(),
            window_count=1,
            warnings=self.warnings,
        )


class StaticMetric:
    name = "static"

    def __init__(self) -> None:
        self.calls = 0

    def compute(self, scored: ScoredDocument) -> MetricResult:
        self.calls += 1
        return MetricResult(name=self.name, values={"value": 1.0})


def _pipeline(
    loaded: LoadedText,
    *,
    sentences: tuple[Sentence, ...] | None = None,
    metrics: tuple[StaticMetric | PerplexityMetric, ...] | None = None,
) -> tuple[AnalyzeDocument, FakeReader, FakeSegmenter, FakeScorer]:
    if sentences is None:
        sentences = (
            Sentence(index=0, start=0, end=11, text="Привет мир."),
            Sentence(index=1, start=12, end=21, text="Это тест."),
        )
    reader = FakeReader(loaded)
    segmenter = FakeSegmenter(sentences)
    scorer = FakeScorer(warnings=("scorer warning", "reader warning"))
    pipeline = AnalyzeDocument(
        reader=reader,
        normalizer=FakeNormalizer(),
        segmenter=segmenter,
        scorer=scorer,
        metrics=metrics or (StaticMetric(), PerplexityMetric()),
    )
    return pipeline, reader, segmenter, scorer


def test_pipeline_builds_report_and_scores_once() -> None:
    loaded = LoadedText(
        text="  Привет мир. Это тест.  ",
        source="doc.txt",
        format="txt",
        warnings=("reader warning",),
    )
    pipeline, reader, segmenter, scorer = _pipeline(loaded)

    report = pipeline(Path("doc.txt"))

    assert reader.calls == 1
    assert segmenter.calls == 1
    assert scorer.calls == 1
    assert report.schema_version == 1
    assert report.document.source == "doc.txt"
    assert report.document.format == "txt"
    assert report.document.characters == len("Привет мир. Это тест.")
    assert report.document.sentences == 2
    assert report.model == model_info()
    assert report.warnings == ("reader warning", "scorer warning")
    assert report.metric("static").values["value"] == 1.0
    assert len(report.sentence_stats) == 2


def test_pipeline_requires_at_least_one_metric() -> None:
    loaded = LoadedText(text="текст", source="doc.txt", format="txt")

    with pytest.raises(ValueError, match="metric"):
        AnalyzeDocument(
            reader=FakeReader(loaded),
            normalizer=FakeNormalizer(),
            segmenter=FakeSegmenter(()),
            scorer=FakeScorer(),
            metrics=(),
        )


def test_pipeline_fails_fast_on_empty_text() -> None:
    loaded = LoadedText(text="   ", source="doc.txt", format="txt")
    pipeline, _, segmenter, scorer = _pipeline(loaded)

    with pytest.raises(EmptyDocumentError, match="пуст"):
        pipeline(Path("doc.txt"))

    assert segmenter.calls == 0
    assert scorer.calls == 0


def test_pipeline_fails_when_segmenter_returns_nothing() -> None:
    loaded = LoadedText(text="Привет мир.", source="doc.txt", format="txt")
    pipeline, _, segmenter, scorer = _pipeline(loaded, sentences=())

    with pytest.raises(EmptyDocumentError, match="предложения"):
        pipeline(Path("doc.txt"))

    assert segmenter.calls == 1
    assert scorer.calls == 0
