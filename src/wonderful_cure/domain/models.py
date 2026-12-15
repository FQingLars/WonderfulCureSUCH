"""Domain models shared by the analyzer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Sentence:
    index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class Document:
    text: str
    sentences: tuple[Sentence, ...]
    source: str
    format: str


@dataclass(frozen=True, slots=True)
class TokenScore:
    """One scored content token.

    ``logprob`` is the model log-probability of the observed token,
    ``rank`` is its 1-based rank in the model distribution, and ``entropy``
    is the predictive entropy of that distribution.
    """

    index: int
    token_id: int
    text: str
    start: int
    end: int
    sentence_index: int | None
    logprob: float
    rank: int
    entropy: float


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str
    revision: str | None
    local_path: str
    device: str
    dtype: str
    context_window: int
    window_stride: int
    vocab_size: int


@dataclass(frozen=True, slots=True)
class ScoredDocument:
    document: Document
    tokens: tuple[TokenScore, ...]
    model: ModelInfo
    window_count: int
    warnings: tuple[str, ...] = ()


MetricValue = float | int | str | bool | None


@dataclass(frozen=True, slots=True)
class MetricResult:
    name: str
    values: Mapping[str, MetricValue]


@dataclass(frozen=True, slots=True)
class SentenceStats:
    index: int
    start: int
    end: int
    token_count: int
    nll_mean: float
    perplexity: float


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    source: str
    format: str
    characters: int
    sentences: int


@dataclass(frozen=True, slots=True)
class FuzzyLevel:
    """One level of the empirical fuzzy classification."""

    key: str
    label: str
    center: float
    membership: float


@dataclass(frozen=True, slots=True)
class InterpretationComponent:
    """A metric normalised to the empirical AI-likeness scale."""

    key: str
    label: str
    raw: float
    score: float
    weight: float
    anchor_human: float
    anchor_ai: float
    scale: str


@dataclass(frozen=True, slots=True)
class EmpiricalInterpretation:
    """Uncalibrated, explicitly empirical interpretation of the metrics."""

    method_version: str
    score: float
    primary_level_key: str
    primary_level_label: str
    levels: tuple[FuzzyLevel, ...]
    components: tuple[InterpretationComponent, ...]
    disclaimer: str


@dataclass(frozen=True, slots=True)
class SentenceInterpretation:
    """Empirical interpretation for one sentence.

    Sentences with too few tokens have ``status == "insufficient_tokens"`` and
    no score, levels or components.
    """

    index: int
    start: int
    end: int
    token_count: int
    method_version: str
    status: Literal["scored", "insufficient_tokens"]
    score: float | None = None
    primary_level_key: str | None = None
    primary_level_label: str | None = None
    levels: tuple[FuzzyLevel, ...] = ()
    components: tuple[InterpretationComponent, ...] = ()


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    probability: float
    method_version: str
    selected_method: str
    target: str
    target_label: str
    dataset_name: str
    disclaimer: str


@dataclass(frozen=True, slots=True)
class AnalysisReport:
    schema_version: int
    tool_version: str
    document: DocumentInfo
    model: ModelInfo
    metrics: tuple[MetricResult, ...]
    sentence_stats: tuple[SentenceStats, ...]
    warnings: tuple[str, ...]
    interpretation: EmpiricalInterpretation | None = None
    sentence_interpretations: tuple[SentenceInterpretation, ...] = ()
    calibration: CalibrationResult | None = None

    def metric(self, name: str) -> MetricResult:
        for result in self.metrics:
            if result.name == name:
                return result
        raise KeyError(name)
