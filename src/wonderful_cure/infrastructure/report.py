"""JSON and console report writers."""

from __future__ import annotations

import json
from typing import Any

from wonderful_cure.domain.models import (
    AnalysisReport,
    CalibrationResult,
    EmpiricalInterpretation,
    FuzzyLevel,
    InterpretationComponent,
    SentenceInterpretation,
)
from wonderful_cure.infrastructure.formatting import format_number, format_percent


def _level_to_dict(level: FuzzyLevel) -> dict[str, Any]:
    return {
        "key": level.key,
        "label": level.label,
        "center": level.center,
        "membership": level.membership,
    }


def _component_to_dict(component: InterpretationComponent) -> dict[str, Any]:
    return {
        "key": component.key,
        "label": component.label,
        "raw": component.raw,
        "score": component.score,
        "weight": component.weight,
        "anchor_human": component.anchor_human,
        "anchor_ai": component.anchor_ai,
        "scale": component.scale,
    }


def _interpretation_to_dict(interpretation: EmpiricalInterpretation) -> dict[str, Any]:
    return {
        "method_version": interpretation.method_version,
        "score": interpretation.score,
        "primary_level": {
            "key": interpretation.primary_level_key,
            "label": interpretation.primary_level_label,
        },
        "levels": [_level_to_dict(level) for level in interpretation.levels],
        "components": [_component_to_dict(component) for component in interpretation.components],
        "disclaimer": interpretation.disclaimer,
    }


def _sentence_interpretation_to_dict(item: SentenceInterpretation) -> dict[str, Any]:
    primary_level: dict[str, str] | None = None
    if item.primary_level_key is not None and item.primary_level_label is not None:
        primary_level = {
            "key": item.primary_level_key,
            "label": item.primary_level_label,
        }
    return {
        "index": item.index,
        "start": item.start,
        "end": item.end,
        "token_count": item.token_count,
        "method_version": item.method_version,
        "status": item.status,
        "score": item.score,
        "primary_level": primary_level,
        "levels": [_level_to_dict(level) for level in item.levels],
        "components": [_component_to_dict(component) for component in item.components],
    }


def _calibration_to_dict(calibration: CalibrationResult) -> dict[str, Any]:
    return {
        "probability": calibration.probability,
        "method_version": calibration.method_version,
        "selected_method": calibration.selected_method,
        "target": calibration.target,
        "target_label": calibration.target_label,
        "dataset": calibration.dataset_name,
        "disclaimer": calibration.disclaimer,
    }


def report_to_dict(report: AnalysisReport) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema_version": report.schema_version,
        "tool_version": report.tool_version,
        "document": {
            "source": report.document.source,
            "format": report.document.format,
            "characters": report.document.characters,
            "sentences": report.document.sentences,
        },
        "model": {
            "name": report.model.name,
            "revision": report.model.revision,
            "local_path": report.model.local_path,
            "device": report.model.device,
            "dtype": report.model.dtype,
            "context_window": report.model.context_window,
            "window_stride": report.model.window_stride,
            "vocab_size": report.model.vocab_size,
        },
        "metrics": {metric.name: dict(metric.values) for metric in report.metrics},
        "sentence_stats": [
            {
                "index": item.index,
                "start": item.start,
                "end": item.end,
                "token_count": item.token_count,
                "nll_mean": item.nll_mean,
                "perplexity": item.perplexity,
            }
            for item in report.sentence_stats
        ],
        "sentence_interpretations": [
            _sentence_interpretation_to_dict(item) for item in report.sentence_interpretations
        ],
        "warnings": list(report.warnings),
    }
    if report.interpretation is not None:
        result["empirical_interpretation"] = _interpretation_to_dict(report.interpretation)
    result["calibration"] = (
        _calibration_to_dict(report.calibration) if report.calibration is not None else None
    )
    return result


class JsonReportWriter:
    def render(self, report: AnalysisReport) -> str:
        return (
            json.dumps(
                report_to_dict(report),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


def _bar(score: float, width: int = 20) -> str:
    filled = round(min(1.0, max(0.0, score)) * width)
    return "#" * filled + "-" * (width - filled)


class ConsoleReportWriter:
    def render(self, report: AnalysisReport) -> str:
        perplexity = report.metric("perplexity").values
        entropy = report.metric("entropy").values
        rank = report.metric("rank").values
        curvature = report.metric("curvature").values
        burstiness = report.metric("burstiness").values

        lines = [
            f"Файл: {report.document.source}",
            (
                f"Формат: {report.document.format}; "
                f"символов: {report.document.characters}; "
                f"предложений: {report.document.sentences}"
            ),
            (
                f"Модель: {report.model.name} "
                f"({report.model.device}, {report.model.dtype}); "
                f"окно: {report.model.context_window}, stride: {report.model.window_stride}"
            ),
            (
                f"Перплексия: {format_number(perplexity['value'])} "
                f"(NLL: {format_number(perplexity['nll_mean'])}, "
                f"токенов: {perplexity['token_count']})"
            ),
            (
                f"Энтропия: {format_number(entropy['mean'])} "
                f"(норм.: {format_number(entropy['normalized'])})"
            ),
            (
                f"Ранг: средний {format_number(rank['mean'], 2)}, "
                f"медиана {format_number(rank['median'], 2)}, "
                f"top-1 {format_percent(rank.get('top1_rate'))}, "
                f"top-10 {format_percent(rank.get('top10_rate'))}, "
                f"top-100 {format_percent(rank.get('top100_rate'))}"
            ),
            (
                f"Кривизна: |mean| {format_number(curvature['mean_abs'])}, "
                f"mean {format_number(curvature['mean_signed'])}, "
                f"triplets {curvature['triplet_count']}"
            ),
            (
                f"Burstiness: CV NLL {format_number(burstiness['cv_nll'])}, "
                f"предложений {burstiness['sentence_count']}"
            ),
        ]

        if report.interpretation is not None:
            interpretation = report.interpretation
            top_levels = sorted(
                interpretation.levels,
                key=lambda level: level.membership,
                reverse=True,
            )[:2]
            memberships = "; ".join(f"{level.label} {level.membership:.2f}" for level in top_levels)
            lines.extend(
                (
                    "",
                    (
                        f"Эмпирическая оценка AI-похожести: "
                        f"{interpretation.score:.2f} / 1.00 "
                        f"[{_bar(interpretation.score)}]  "
                        f"{interpretation.primary_level_label}"
                    ),
                    f"Нечёткие уровни: {memberships}",
                    "Важно: это эмпирическая эвристика, не доказательство авторства.",
                )
            )

        if report.calibration is not None:
            calibration = report.calibration
            lines.extend(
                (
                    "",
                    (
                        f"Калиброванная вероятность ({calibration.target_label}): "
                        f"{format_percent(calibration.probability)} "
                        f"({calibration.probability:.3f}) "
                        f"[{_bar(calibration.probability)}]"
                    ),
                    (
                        f"Калибровка: {calibration.method_version}; "
                        f"датасет: {calibration.dataset_name}"
                    ),
                    calibration.disclaimer,
                )
            )

        if report.warnings:
            lines.append("Предупреждения:")
            lines.extend(f"  - {warning}" for warning in report.warnings)

        return "\n".join(lines) + "\n"
