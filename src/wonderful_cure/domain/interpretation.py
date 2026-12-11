"""Empirical, deliberately uncalibrated interpretation of the metrics.

The scale is a fixed heuristic: it makes the metrics easier to read, but it is
not a probability, a percentage of AI-written text, or evidence of authorship.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from wonderful_cure.domain.models import (
    AnalysisReport,
    EmpiricalInterpretation,
    FuzzyLevel,
    InterpretationComponent,
    MetricResult,
    MetricValue,
)
from wonderful_cure.errors import MetricError

METHOD_VERSION = "empirical-ai-likeness-v1"

DISCLAIMER = (
    "Эмпирическая оценка AI-похожести по фиксированным ориентирам. "
    "Не является калиброванной вероятностью, процентом авторства "
    "или доказательством использования ИИ."
)

_FUZZY_WIDTH = 0.25
_FUZZY_LEVELS = (
    ("no_signs", "признаки ИИ не выражены", 0.0),
    ("unlikely", "маловероятно ИИ", 0.25),
    ("medium", "средневероятно", 0.50),
    ("likely", "вероятно ИИ", 0.75),
    ("very_likely", "наиболее вероятно ИИ", 1.0),
)


@dataclass(frozen=True, slots=True)
class _Anchor:
    """Maps a raw metric value to the empirical 0..1 AI-likeness scale."""

    key: str
    label: str
    human: float
    ai: float
    weight: float
    scale: str


# The anchors are conventions, not calibrated thresholds.  They are kept in one
# place so that a future calibration can replace them without touching the
# report or the plotting code.
_ANCHORS = (
    _Anchor("perplexity", "Перплексия", human=30.0, ai=5.0, weight=0.30, scale="log"),
    _Anchor("entropy", "Энтропия", human=0.40, ai=0.10, weight=0.20, scale="linear"),
    _Anchor("rank_mean", "Средний ранг", human=500.0, ai=10.0, weight=0.15, scale="log"),
    _Anchor("rank_top1", "Top-1", human=0.30, ai=0.70, weight=0.15, scale="linear"),
    _Anchor("burstiness", "Burstiness", human=0.70, ai=0.20, weight=0.20, scale="linear"),
)


def _metric(report: AnalysisReport, name: str) -> MetricResult:
    try:
        return report.metric(name)
    except KeyError as exc:
        raise MetricError(f"для интерпретации нет метрики {name!r}") from exc


def _number(values: dict[str, MetricValue], key: str, metric_name: str) -> float:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MetricError(f"метрика {metric_name!r} не содержит числового поля {key!r}")
    result = float(value)
    if not math.isfinite(result):
        raise MetricError(f"метрика {metric_name!r} содержит нечисловое значение {key!r}")
    return result


def _normalize(value: float, anchor: _Anchor) -> float:
    if anchor.scale == "log":
        if value <= 0.0 or anchor.human <= 0.0 or anchor.ai <= 0.0:
            raise MetricError(f"для логарифмической шкалы {anchor.key!r} нужны значения > 0")
        value_scaled = math.log(value)
        human_scaled = math.log(anchor.human)
        ai_scaled = math.log(anchor.ai)
    elif anchor.scale == "linear":
        value_scaled = value
        human_scaled = anchor.human
        ai_scaled = anchor.ai
    else:
        raise MetricError(f"неизвестная шкала интерпретации: {anchor.scale!r}")

    if math.isclose(human_scaled, ai_scaled):
        raise MetricError(f"совпадают якоря интерпретации {anchor.key!r}")

    if ai_scaled > human_scaled:
        ratio = (value_scaled - human_scaled) / (ai_scaled - human_scaled)
    else:
        ratio = (human_scaled - value_scaled) / (human_scaled - ai_scaled)
    return min(1.0, max(0.0, ratio))


def _levels(score: float) -> tuple[FuzzyLevel, ...]:
    levels: list[FuzzyLevel] = []
    for key, label, center in _FUZZY_LEVELS:
        membership = max(0.0, 1.0 - abs(score - center) / _FUZZY_WIDTH)
        levels.append(
            FuzzyLevel(
                key=key,
                label=label,
                center=center,
                membership=membership,
            )
        )
    return tuple(levels)


def interpret_empirically(report: AnalysisReport) -> EmpiricalInterpretation:
    """Build a transparent empirical interpretation from five metrics.

    Raises:
        MetricError: if the report lacks a metric or a numeric value needed for
            the heuristic.
    """

    perplexity = _metric(report, "perplexity")
    entropy = _metric(report, "entropy")
    rank = _metric(report, "rank")
    burstiness = _metric(report, "burstiness")

    normalized_entropy = entropy.values.get("normalized")
    if normalized_entropy is None:
        raise MetricError("нормированная энтропия недоступна: неизвестен размер словаря")

    raw_values = {
        "perplexity": _number(dict(perplexity.values), "value", "perplexity"),
        "entropy": _number(dict(entropy.values), "normalized", "entropy"),
        "rank_mean": _number(dict(rank.values), "mean", "rank"),
        "rank_top1": _number(dict(rank.values), "top1_rate", "rank"),
        "burstiness": _number(dict(burstiness.values), "cv_nll", "burstiness"),
    }

    components = tuple(
        InterpretationComponent(
            key=anchor.key,
            label=anchor.label,
            raw=raw_values[anchor.key],
            score=_normalize(raw_values[anchor.key], anchor),
            weight=anchor.weight,
            anchor_human=anchor.human,
            anchor_ai=anchor.ai,
            scale=anchor.scale,
        )
        for anchor in _ANCHORS
    )

    total_weight = sum(component.weight for component in components)
    if not math.isclose(total_weight, 1.0, abs_tol=1e-9):
        raise MetricError(f"сумма весов интерпретации должна быть 1.0, получено {total_weight}")

    score = sum(component.score * component.weight for component in components)
    levels = _levels(score)
    primary = max(levels, key=lambda level: level.membership)

    return EmpiricalInterpretation(
        method_version=METHOD_VERSION,
        score=score,
        primary_level_key=primary.key,
        primary_level_label=primary.label,
        levels=levels,
        components=components,
        disclaimer=DISCLAIMER,
    )
