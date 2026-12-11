"""Benchmark the analysis pipeline with stage-level timing.

Run from the repository root:

    uv run python benchmarks/benchmark_analysis.py path/to/work.pdf \
        --model Qwen/Qwen2.5-0.5B --repeat 2

The first run includes model loading; later runs reuse the loaded model.
The result is written to stdout or to ``--json-out``.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import TypeVar

from wonderful_cure.application.pipeline import AnalyzeDocument
from wonderful_cure.application.ports import (
    DocumentReader,
    LoadedText,
    Metric,
    SentenceSegmenter,
    TextNormalizer,
    TokenScorer,
)
from wonderful_cure.config import AnalysisConfig, ModelConfig
from wonderful_cure.domain.interpretation import interpret_empirically
from wonderful_cure.domain.metrics import (
    BurstinessMetric,
    CurvatureMetric,
    EntropyMetric,
    PerplexityMetric,
    RankMetric,
)
from wonderful_cure.domain.models import (
    Document,
    MetricResult,
    ScoredDocument,
    Sentence,
)
from wonderful_cure.infrastructure.hf_scorer import HfTokenScorer
from wonderful_cure.infrastructure.model_store import LocalModelStore
from wonderful_cure.infrastructure.readers import (
    CompositeDocumentReader,
    RazdelSentenceSegmenter,
    UnicodeTextNormalizer,
)
from wonderful_cure.infrastructure.report import JsonReportWriter

T = TypeVar("T")


class Timer:
    """Accumulate wall-clock time by stage."""

    def __init__(self) -> None:
        self.records: dict[str, float] = {}

    def measure(
        self,
        label: str,
        function: Callable[..., T],
        *args: object,
        **kwargs: object,
    ) -> T:
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - started
            self.records[label] = self.records.get(label, 0.0) + elapsed


class TimedReader:
    def __init__(self, inner: DocumentReader, timer: Timer) -> None:
        self._inner = inner
        self._timer = timer

    def read(self, path: Path) -> LoadedText:
        return self._timer.measure("read", self._inner.read, path)


class TimedNormalizer:
    def __init__(self, inner: TextNormalizer, timer: Timer) -> None:
        self._inner = inner
        self._timer = timer

    def normalize(self, text: str) -> str:
        return self._timer.measure("normalize", self._inner.normalize, text)


class TimedSegmenter:
    def __init__(self, inner: SentenceSegmenter, timer: Timer) -> None:
        self._inner = inner
        self._timer = timer

    def segment(self, text: str) -> tuple[Sentence, ...]:
        return self._timer.measure("segment", self._inner.segment, text)


class TimedScorer:
    def __init__(self, inner: TokenScorer, timer: Timer) -> None:
        self._inner = inner
        self._timer = timer
        self.last_scored: ScoredDocument | None = None

    def score(self, document: Document) -> ScoredDocument:
        scored = self._timer.measure("score", self._inner.score, document)
        self.last_scored = scored
        return scored


class TimedMetric:
    def __init__(self, inner: Metric, timer: Timer) -> None:
        self._inner = inner
        self._timer = timer
        self.name = inner.name

    def compute(self, scored: ScoredDocument) -> MetricResult:
        return self._timer.measure(f"metric:{self.name}", self._inner.compute, scored)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="TXT, DOCX или PDF.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--local-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "float16", "bfloat16"),
    )
    parser.add_argument("--max-context-tokens", type=int, default=512)
    parser.add_argument("--stride-tokens", type=int, default=128)
    parser.add_argument("--min-sentence-tokens", type=int, default=3)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Число прогонов; первый включает загрузку модели.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat должен быть >= 1")
    if not args.path.is_file():
        parser.error(f"файл не найден: {args.path}")
    return args


def _run_once(
    *,
    path: Path,
    reader: DocumentReader,
    normalizer: TextNormalizer,
    segmenter: SentenceSegmenter,
    scorer: TokenScorer,
    min_sentence_tokens: int,
) -> dict[str, object]:
    timer = Timer()
    timed_scorer = TimedScorer(scorer, timer)
    metrics = (
        TimedMetric(PerplexityMetric(), timer),
        TimedMetric(EntropyMetric(), timer),
        TimedMetric(RankMetric(), timer),
        TimedMetric(CurvatureMetric(), timer),
        TimedMetric(BurstinessMetric(min_sentence_tokens), timer),
    )
    pipeline = AnalyzeDocument(
        reader=TimedReader(reader, timer),
        normalizer=TimedNormalizer(normalizer, timer),
        segmenter=TimedSegmenter(segmenter, timer),
        scorer=timed_scorer,
        metrics=metrics,
        schema_version=2,
    )

    started = time.perf_counter()
    report = pipeline(path)
    interpretation = timer.measure("interpretation", interpret_empirically, report)
    report = replace(report, interpretation=interpretation)
    json_text = timer.measure("json_render", JsonReportWriter().render, report)
    total_seconds = time.perf_counter() - started

    if timed_scorer.last_scored is None:
        raise RuntimeError("скоринг не вернул результат")
    scored = timed_scorer.last_scored
    analysis_seconds = timer.records.get("score", 0.0)
    tokens = len(scored.tokens)

    return {
        "document": asdict(report.document),
        "model": asdict(report.model),
        "scoring": {
            "tokens": tokens,
            "windows": scored.window_count,
            "seconds": round(analysis_seconds, 6),
            "tokens_per_second": round(tokens / analysis_seconds, 2)
            if analysis_seconds > 0
            else None,
        },
        "timings_seconds": {key: round(value, 6) for key, value in timer.records.items()},
        "total_seconds": round(total_seconds, 6),
        "json_bytes": len(json_text.encode("utf-8")),
        "metrics": {metric.name: dict(metric.values) for metric in report.metrics},
        "interpretation": {
            "method_version": interpretation.method_version,
            "score": interpretation.score,
            "primary_level": {
                "key": interpretation.primary_level_key,
                "label": interpretation.primary_level_label,
            },
        },
        "warnings": list(report.warnings),
    }


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(message)s",
    )

    model_config = ModelConfig(
        name=args.model,
        revision=args.revision,
        local_dir=args.local_dir,
        device=args.device,
        dtype=args.dtype,
        max_context_tokens=args.max_context_tokens,
        stride_tokens=args.stride_tokens,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    analysis_config = AnalysisConfig(min_sentence_tokens=args.min_sentence_tokens)
    store = LocalModelStore(model_config.local_dir)
    scorer = HfTokenScorer(model_config, store=store)
    reader = CompositeDocumentReader()
    normalizer = UnicodeTextNormalizer()
    segmenter = RazdelSentenceSegmenter()

    runs: list[dict[str, object]] = []
    for index in range(args.repeat):
        logging.info("Прогон %d/%d", index + 1, args.repeat)
        runs.append(
            _run_once(
                path=args.path,
                reader=reader,
                normalizer=normalizer,
                segmenter=segmenter,
                scorer=scorer,
                min_sentence_tokens=analysis_config.min_sentence_tokens,
            )
        )

    totals = [float(run["total_seconds"]) for run in runs]
    result: dict[str, object] = {
        "tool": "wonderful-cure",
        "path": str(args.path),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "runs": runs,
        "summary": {
            "repeat": len(runs),
            "min_total_seconds": round(min(totals), 6),
            "median_total_seconds": round(statistics.median(totals), 6),
            "max_total_seconds": round(max(totals), 6),
        },
    }
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    if args.json_out is None:
        print(text, end="")
    else:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
        print(f"JSON: {args.json_out}")


if __name__ == "__main__":
    main()
