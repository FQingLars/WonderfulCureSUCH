"""CLI entrypoint and composition root."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from wonderful_cure.application.pipeline import AnalyzeDocument
from wonderful_cure.config import AppConfig, load_config, with_model_overrides
from wonderful_cure.domain.calibration import apply_calibration
from wonderful_cure.domain.interpretation import interpret_empirically, interpret_sentences
from wonderful_cure.domain.metrics import (
    BurstinessMetric,
    CurvatureMetric,
    EntropyMetric,
    PerplexityMetric,
    RankMetric,
)
from wonderful_cure.errors import AnalysisError, ConfigurationError
from wonderful_cure.infrastructure.calibration_io import load_calibration_artifact
from wonderful_cure.infrastructure.hf_scorer import HfTokenScorer
from wonderful_cure.infrastructure.interpretation_plot import write_interpretation_png
from wonderful_cure.infrastructure.marking import (
    marked_legend,
    validate_marked_output,
    write_marked_document,
)
from wonderful_cure.infrastructure.model_store import LocalModelStore
from wonderful_cure.infrastructure.readers import (
    CompositeDocumentReader,
    RazdelSentenceSegmenter,
    UnicodeTextNormalizer,
)
from wonderful_cure.infrastructure.report import ConsoleReportWriter, JsonReportWriter

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Статистический анализатор курсовых и научных работ.",
)


def _build_config(
    config_path: Path | None,
    *,
    model: str | None,
    revision: str | None,
    device: str | None,
    dtype: str | None,
    max_context_tokens: int | None,
    stride_tokens: int | None,
    local_files_only: bool,
    trust_remote_code: bool,
    min_sentence_tokens: int | None,
    min_marked_tokens: int | None,
) -> AppConfig:
    model_updates: dict[str, object] = {}
    if model is not None:
        model_updates["name"] = model
    if revision is not None:
        model_updates["revision"] = revision
    if device is not None:
        model_updates["device"] = device
    if dtype is not None:
        model_updates["dtype"] = dtype
    if max_context_tokens is not None:
        model_updates["max_context_tokens"] = max_context_tokens
    if stride_tokens is not None:
        model_updates["stride_tokens"] = stride_tokens
    if local_files_only:
        model_updates["local_files_only"] = True
    if trust_remote_code:
        model_updates["trust_remote_code"] = True

    config = with_model_overrides(load_config(config_path), model_updates)
    if min_sentence_tokens is None and min_marked_tokens is None:
        return config

    data = config.model_dump()
    if min_sentence_tokens is not None:
        data["analysis"]["min_sentence_tokens"] = min_sentence_tokens
    if min_marked_tokens is not None:
        data["analysis"]["min_marked_tokens"] = min_marked_tokens
    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"некорректные параметры:\n{exc}") from exc


@app.command()
def analyze(
    path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="TXT, DOCX или PDF с анализируемым текстом.",
        ),
    ],
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="TOML-конфиг."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Hugging Face repo id или путь к локальной модели."),
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option("--revision", help="Ревизия модели (branch, tag или commit)."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="auto, cpu, cuda или mps."),
    ] = None,
    dtype: Annotated[
        str | None,
        typer.Option("--dtype", help="auto, float32, float16 или bfloat16."),
    ] = None,
    max_context_tokens: Annotated[
        int | None,
        typer.Option("--max-context-tokens", min=2, help="Размер окна скоринга."),
    ] = None,
    stride_tokens: Annotated[
        int | None,
        typer.Option("--stride-tokens", min=1, help="Перекрытие соседних окон."),
    ] = None,
    local_files_only: Annotated[
        bool,
        typer.Option("--local-files-only", help="Не обращаться к сети за моделью."),
    ] = False,
    trust_remote_code: Annotated[
        bool,
        typer.Option("--trust-remote-code", help="Разрешить custom code из модели."),
    ] = False,
    min_sentence_tokens: Annotated[
        int | None,
        typer.Option("--min-sentence-tokens", min=1, help="Минимум токенов для burstiness."),
    ] = None,
    min_marked_tokens: Annotated[
        int | None,
        typer.Option(
            "--min-marked-tokens",
            min=1,
            help="Минимум токенов для оценки предложения при разметке.",
        ),
    ] = None,
    marked_out: Annotated[
        Path | None,
        typer.Option("--marked-out", help="Куда сохранить DOCX/PDF с подсветкой предложений."),
    ] = None,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", "-o", help="Куда записать JSON-отчёт."),
    ] = None,
    png_out: Annotated[
        Path | None,
        typer.Option("--png-out", help="Куда записать PNG с визуализацией."),
    ] = None,
    calibration: Annotated[
        Path | None,
        typer.Option(
            "--calibration",
            help="JSON-артефакт калибровки для документной вероятности.",
        ),
    ] = None,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Не печатать сводку в консоль."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Подробный лог."),
    ] = False,
) -> None:
    """Посчитать метрики для одного документа."""

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
    )

    if marked_out is not None:
        validate_marked_output(path, marked_out, path.suffix.lower().lstrip("."))

    calibration_artifact = (
        load_calibration_artifact(calibration) if calibration is not None else None
    )

    config = _build_config(
        config_path,
        model=model,
        revision=revision,
        device=device,
        dtype=dtype,
        max_context_tokens=max_context_tokens,
        stride_tokens=stride_tokens,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        min_sentence_tokens=min_sentence_tokens,
        min_marked_tokens=min_marked_tokens,
    )

    pipeline = AnalyzeDocument(
        reader=CompositeDocumentReader(),
        normalizer=UnicodeTextNormalizer(),
        segmenter=RazdelSentenceSegmenter(),
        scorer=HfTokenScorer(config.model),
        metrics=(
            PerplexityMetric(),
            EntropyMetric(),
            RankMetric(),
            CurvatureMetric(),
            BurstinessMetric(config.analysis.min_sentence_tokens),
        ),
    )

    result = pipeline.run(path)
    report = result.report
    interpretation = interpret_empirically(report)
    sentence_interpretations = interpret_sentences(
        result.scored,
        min_tokens=config.analysis.min_marked_tokens,
    )
    calibration_result = (
        apply_calibration(interpretation.score, calibration_artifact)
        if calibration_artifact is not None
        else None
    )
    report = replace(
        report,
        schema_version=4,
        interpretation=interpretation,
        sentence_interpretations=sentence_interpretations,
        calibration=calibration_result,
    )

    if marked_out is not None:
        marking_warnings = write_marked_document(
            path,
            marked_out,
            result.scored.document,
            sentence_interpretations,
        )
        if marking_warnings:
            report = replace(
                report,
                warnings=tuple(dict.fromkeys((*report.warnings, *marking_warnings))),
            )

    if not quiet:
        typer.echo(ConsoleReportWriter().render(report), nl=False)
        if marked_out is not None:
            typer.echo(marked_legend())

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(JsonReportWriter().render(report), encoding="utf-8")
        if not quiet:
            typer.echo(f"JSON: {json_out}")

    if png_out is not None:
        write_interpretation_png(report, interpretation, png_out)
        if not quiet:
            typer.echo(f"PNG: {png_out}")

    if marked_out is not None and not quiet:
        typer.echo(f"Разметка: {marked_out}")


@app.command("download-model")
def download_model(
    model: Annotated[str, typer.Argument(help="Hugging Face repo id.")],
    revision: Annotated[
        str | None,
        typer.Option("--revision", help="Ревизия модели (branch, tag или commit)."),
    ] = None,
    local_dir: Annotated[
        Path,
        typer.Option("--local-dir", help="Каталог для локальных моделей."),
    ] = Path("models"),
    force: Annotated[
        bool,
        typer.Option("--force", help="Перекачать файлы заново."),
    ] = False,
) -> None:
    """Скачать модель в локальный каталог проекта."""

    store = LocalModelStore(local_dir)
    typer.echo(str(store.download(model, revision, force=force)))


def main() -> None:
    try:
        app()
    except AnalysisError as exc:
        typer.echo(f"ошибка: {exc}", err=True)
        raise SystemExit(2) from None
    except KeyboardInterrupt:
        typer.echo("прервано", err=True)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
