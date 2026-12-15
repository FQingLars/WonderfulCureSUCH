"""Извлечение признаков анализатора для Ru-hard-detection-dataset.

Скрипт читает локальный датасет, считает документные метрики и эмпирический
индекс, после чего пишет JSONL-кеш. Повторный запуск с тем же ``--output``
пропускает уже обработанные пары ``(id, source)`` — это важно, потому что
скоринг на CPU занимает заметное время.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from calibration.ru_hard import (
    SOURCE_ORDER,
    SUPPORTED_GENRES,
    RuHardRecord,
    assign_group_splits,
    load_genre,
    select_groups,
)
from wonderful_cure import __version__
from wonderful_cure.config import ModelConfig
from wonderful_cure.domain.interpretation import interpret_empirically
from wonderful_cure.domain.metrics import (
    BurstinessMetric,
    CurvatureMetric,
    EntropyMetric,
    PerplexityMetric,
    RankMetric,
    sentence_stats,
)
from wonderful_cure.domain.models import AnalysisReport, Document, DocumentInfo
from wonderful_cure.infrastructure.hf_scorer import HfTokenScorer
from wonderful_cure.infrastructure.readers import RazdelSentenceSegmenter, UnicodeTextNormalizer

FEATURE_SCHEMA_VERSION = 1


def analyze_text(text: str, scorer: HfTokenScorer, *, source: str) -> dict[str, Any]:
    """Считает один документ без чтения файла и возвращает признаки."""

    normalizer = UnicodeTextNormalizer()
    segmenter = RazdelSentenceSegmenter()
    normalized = normalizer.normalize(text)
    if not normalized.strip():
        raise ValueError("пустой текст после нормализации")
    sentences = segmenter.segment(normalized)
    document = Document(
        text=normalized,
        sentences=sentences,
        source=source,
        format="txt",
    )
    started = time.perf_counter()
    scored = scorer.score(document)
    scoring_seconds = time.perf_counter() - started
    metrics = (
        PerplexityMetric(),
        EntropyMetric(),
        RankMetric(),
        CurvatureMetric(),
        BurstinessMetric(),
    )
    results = tuple(metric.compute(scored) for metric in metrics)
    stats = sentence_stats(scored, min_tokens=1)
    report = AnalysisReport(
        schema_version=3,
        tool_version=__version__,
        document=DocumentInfo(
            source=source,
            format="txt",
            characters=len(normalized),
            sentences=len(sentences),
        ),
        model=scored.model,
        metrics=results,
        sentence_stats=stats,
        warnings=scored.warnings,
    )
    interpretation = interpret_empirically(report)
    return {
        "empirical_score": interpretation.score,
        "primary_level": interpretation.primary_level_key,
        "primary_level_label": interpretation.primary_level_label,
        "components": {component.key: component.score for component in interpretation.components},
        "metrics": {result.name: dict(result.values) for result in results},
        "characters": len(normalized),
        "sentences": len(sentences),
        "tokens": len(scored.tokens),
        "window_count": scored.window_count,
        "warnings": list(scored.warnings),
        "scoring_seconds": round(scoring_seconds, 4),
        "model": {
            "name": scored.model.name,
            "revision": scored.model.revision,
            "dtype": scored.model.dtype,
            "device": scored.model.device,
        },
    }


def _record_key(record: RuHardRecord) -> tuple[int, str]:
    return (record.id, record.source)


def _load_done(path: Path, model_name: str) -> set[tuple[int, str]]:
    if not path.is_file():
        return set()
    done: set[tuple[int, str]] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: повреждённый JSONL") from error
            cached_model = item.get("model", {}).get("name")
            if cached_model != model_name:
                raise ValueError(
                    f"{path}: кеш построен моделью {cached_model!r}, а запущена {model_name!r}; "
                    "укажите другой --output"
                )
            done.add((int(item["id"]), str(item["source"])))
    return done


def extract(
    records: tuple[RuHardRecord, ...],
    *,
    output: Path,
    model_config: ModelConfig,
    resume: bool = True,
    limit_groups: int | None = None,
    seed: int = 0,
    quiet: bool = False,
) -> dict[str, Any]:
    """Считает признаки и дописывает их в JSONL; возвращает сводку."""

    selected = select_groups(records, limit_groups=limit_groups, seed=seed)
    selected = assign_group_splits(selected, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(output, model_config.name) if resume else set()
    if not resume and output.exists():
        output.unlink()

    scorer = HfTokenScorer(model_config)
    processed = 0
    skipped = 0
    failures: list[dict[str, Any]] = []
    started = time.perf_counter()
    with output.open("a", encoding="utf-8") as handle:
        for record in selected:
            if _record_key(record) in done:
                skipped += 1
                continue
            source = f"ru-hard:{record.genre}:{record.id}:{record.source}"
            try:
                features = analyze_text(record.text, scorer, source=source)
            except Exception as error:
                failures.append(
                    {
                        "id": record.id,
                        "source": record.source,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            item: dict[str, Any] = {
                "schema_version": FEATURE_SCHEMA_VERSION,
                "id": record.id,
                "source": record.source,
                "label": record.label if record.source != "ai+rew" else None,
                "split": record.split,
                "genre": record.genre,
                "origin": record.origin,
                "generator": record.generator,
                "paraphrasing_type": record.paraphrasing_type,
                "text_sha256": hashlib.sha256(record.text.encode("utf-8")).hexdigest(),
                **features,
            }
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            processed += 1
            if not quiet and processed % 5 == 0:
                elapsed = time.perf_counter() - started
                rate = processed / elapsed if elapsed > 0 else 0.0
                remaining = len(selected) - processed - skipped
                eta = remaining / rate if rate > 0 else 0.0
                print(
                    f"обработано {processed}, пропущено {skipped}, ошибок {len(failures)}; "
                    f"{rate:.2f} док/с; ETA {eta / 60:.1f} мин",
                    file=sys.stderr,
                )

    elapsed = time.perf_counter() - started
    summary = {
        "output": str(output),
        "selected": len(selected),
        "processed": processed,
        "skipped": skipped,
        "failures": failures,
        "elapsed_seconds": round(elapsed, 2),
        "model": model_config.name,
        "splits": {
            split: sum(1 for record in selected if record.split == split)
            for split in ("train", "validation", "test")
        },
        "sources": {
            source: sum(1 for record in selected if record.source == source)
            for source in SOURCE_ORDER
        },
    }
    if not quiet:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/ru-hard-detection"))
    parser.add_argument("--genre", choices=SUPPORTED_GENRES, default="scientific_texts")
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("reports/ru-hard-features.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--revision")
    parser.add_argument("--local-dir", type=Path, default=Path("models"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-context-tokens", type=int, default=512)
    parser.add_argument("--stride-tokens", type=int, default=128)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    records = load_genre(args.root, args.genre)
    config = ModelConfig(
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
    summary = extract(
        records,
        output=args.output,
        model_config=config,
        resume=not args.no_resume,
        limit_groups=args.limit_groups,
        seed=args.seed,
        quiet=args.quiet,
    )
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
