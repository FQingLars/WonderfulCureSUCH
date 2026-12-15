"""Применение калиброванного артефакта к документному индексу.

Модуль чистый: не читает файлы и не зависит от scikit-learn. Загрузка и
валидация JSON-артефакта живут в infrastructure. ``CalibrationArtifact``
описывает уже проверенную модель; ``apply_calibration`` превращает
эмпирический индекс в вероятность для заявленной цели и возвращает
метаданные для отчёта.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from wonderful_cure.domain.models import CalibrationResult

CALIBRATION_SCHEMA_VERSION = 2
TARGET_HUMAN_VS_AI = "human_vs_ai"
TARGET_HUMAN_VS_ANY_AI = "human_vs_any_ai"
TARGET_LABELS: dict[str, str] = {
    TARGET_HUMAN_VS_AI: "человек против сгенерированного ИИ-текста",
    TARGET_HUMAN_VS_ANY_AI: "человек против любого ИИ-участия (генерация или перефраз)",
}
SELECTED_METHODS = ("platt", "isotonic")

CalibrationMethod = Literal["platt", "isotonic"]


def _validate_score(score: float) -> float:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("эмпирический индекс должен быть числом")
    value = float(score)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("эмпирический индекс должен быть в диапазоне [0, 1]")
    return value


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


@dataclass(frozen=True, slots=True)
class PlattParameters:
    coefficient: float
    intercept: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.coefficient) or self.coefficient <= 0.0:
            raise ValueError("коэффициент Platt должен быть положительным конечным числом")
        if not math.isfinite(self.intercept):
            raise ValueError("свободный член Platt должен быть конечным числом")

    def predict(self, score: float) -> float:
        value = _validate_score(score)
        return _sigmoid(self.coefficient * value + self.intercept)

    def predict_many(self, scores: Sequence[float]) -> tuple[float, ...]:
        return tuple(self.predict(score) for score in scores)


@dataclass(frozen=True, slots=True)
class IsotonicParameters:
    x: tuple[float, ...]
    y: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.x or len(self.x) != len(self.y):
            raise ValueError("узлы isotonic должны быть непустыми и одинаковой длины")
        for value in (*self.x, *self.y):
            if not math.isfinite(value):
                raise ValueError("узлы isotonic должны быть конечными числами")
        if any(not 0.0 <= value <= 1.0 for value in (*self.x, *self.y)):
            raise ValueError("узлы isotonic должны лежать в [0, 1]")
        if any(left >= right for left, right in zip(self.x, self.x[1:], strict=False)):
            raise ValueError("x-узлы isotonic должны строго возрастать")
        if any(left > right for left, right in zip(self.y, self.y[1:], strict=False)):
            raise ValueError("y-узлы isotonic должны быть неубывающими")

    def predict(self, score: float) -> float:
        value = _validate_score(score)
        if value <= self.x[0]:
            return self.y[0]
        if value >= self.x[-1]:
            return self.y[-1]
        right = bisect_left(self.x, value)
        if self.x[right] == value:
            return self.y[right]
        left = right - 1
        x0, x1 = self.x[left], self.x[right]
        y0, y1 = self.y[left], self.y[right]
        fraction = (value - x0) / (x1 - x0)
        return y0 + fraction * (y1 - y0)

    def predict_many(self, scores: Sequence[float]) -> tuple[float, ...]:
        return tuple(self.predict(score) for score in scores)


@dataclass(frozen=True, slots=True)
class CalibrationArtifact:
    schema_version: int
    method_version: str
    target: str
    dataset_name: str
    selected_method: CalibrationMethod
    platt: PlattParameters
    isotonic: IsotonicParameters
    disclaimer: str

    def __post_init__(self) -> None:
        if self.schema_version != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"поддерживается только схема калибровки {CALIBRATION_SCHEMA_VERSION}")
        if not self.method_version.strip():
            raise ValueError("не указана версия метода калибровки")
        if self.target not in TARGET_LABELS:
            raise ValueError(f"неизвестная цель калибровки: {self.target!r}")
        if not self.dataset_name.strip():
            raise ValueError("не указано название датасета калибровки")
        if self.selected_method not in SELECTED_METHODS:
            raise ValueError(f"неизвестный метод калибровки: {self.selected_method!r}")
        if not self.disclaimer.strip():
            raise ValueError("артефакт калибровки должен содержать дисклеймер")

    @property
    def target_label(self) -> str:
        return TARGET_LABELS[self.target]

    def predict(self, score: float) -> float:
        value = _validate_score(score)
        if self.selected_method == "platt":
            return self.platt.predict(value)
        return self.isotonic.predict(value)


def apply_calibration(score: float, artifact: CalibrationArtifact) -> CalibrationResult:
    """Возвращает калиброванную вероятность и метаданные артефакта."""

    probability = artifact.predict(score)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("калиброванная вероятность вне [0, 1]")
    return CalibrationResult(
        probability=probability,
        method_version=artifact.method_version,
        selected_method=artifact.selected_method,
        target=artifact.target,
        target_label=artifact.target_label,
        dataset_name=artifact.dataset_name,
        disclaimer=artifact.disclaimer,
    )
