"""Deterministic text metrics computed from model token scores."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from math import exp, log
from statistics import mean, median, pstdev

from wonderful_cure.domain.models import MetricResult, ScoredDocument, SentenceStats, TokenScore
from wonderful_cure.errors import MetricError


def tokens_by_sentence(scored: ScoredDocument) -> dict[int, list[TokenScore]]:
    """Group content tokens by sentence, preserving token order."""

    grouped: dict[int, list[TokenScore]] = defaultdict(list)
    for token in scored.tokens:
        if token.sentence_index is not None:
            grouped[token.sentence_index].append(token)
    return dict(grouped)


def sentence_stats(
    scored: ScoredDocument,
    *,
    min_tokens: int = 1,
) -> tuple[SentenceStats, ...]:
    """Per-sentence NLL and perplexity for sentences with enough tokens."""

    if min_tokens < 1:
        raise ValueError("min_tokens must be positive")

    grouped = tokens_by_sentence(scored)
    result: list[SentenceStats] = []
    for sentence in scored.document.sentences:
        tokens = grouped.get(sentence.index, [])
        if len(tokens) < min_tokens:
            continue
        nll_mean = mean(-token.logprob for token in tokens)
        result.append(
            SentenceStats(
                index=sentence.index,
                start=sentence.start,
                end=sentence.end,
                token_count=len(tokens),
                nll_mean=nll_mean,
                perplexity=exp(nll_mean),
            )
        )
    return tuple(result)


class PerplexityMetric:
    name = "perplexity"

    def compute(self, scored: ScoredDocument) -> MetricResult:
        tokens = scored.tokens
        if not tokens:
            raise MetricError("нет токенов для расчёта перплексии")

        nll_mean = mean(-token.logprob for token in tokens)
        return MetricResult(
            name=self.name,
            values={
                "value": exp(nll_mean),
                "nll_mean": nll_mean,
                "token_count": len(tokens),
            },
        )


class EntropyMetric:
    name = "entropy"

    def compute(self, scored: ScoredDocument) -> MetricResult:
        tokens = scored.tokens
        if not tokens:
            raise MetricError("нет токенов для расчёта энтропии")

        entropy_mean = mean(token.entropy for token in tokens)
        vocab_size = scored.model.vocab_size
        normalized = entropy_mean / log(vocab_size) if vocab_size > 1 else None
        return MetricResult(
            name=self.name,
            values={
                "mean": entropy_mean,
                "normalized": normalized,
                "token_count": len(tokens),
                "vocab_size": vocab_size,
            },
        )


class RankMetric:
    name = "rank"

    def __init__(self, top_k: Sequence[int] = (1, 10, 100)) -> None:
        if not top_k or any(k <= 0 for k in top_k):
            raise ValueError("top_k values must be positive")
        self._top_k = tuple(sorted(set(top_k)))

    def compute(self, scored: ScoredDocument) -> MetricResult:
        tokens = scored.tokens
        if not tokens:
            raise MetricError("нет токенов для расчёта рангов")

        ranks = [token.rank for token in tokens]
        values: dict[str, float | int] = {
            "mean": mean(ranks),
            "median": median(ranks),
            "token_count": len(ranks),
        }
        for k in self._top_k:
            values[f"top{k}_rate"] = sum(rank <= k for rank in ranks) / len(ranks)
        return MetricResult(name=self.name, values=values)


class CurvatureMetric:
    """Second difference of log-likelihood along tokens within a sentence."""

    name = "curvature"

    def compute(self, scored: ScoredDocument) -> MetricResult:
        grouped = tokens_by_sentence(scored)
        curvatures: list[float] = []
        for sentence in scored.document.sentences:
            tokens = grouped.get(sentence.index, [])
            if len(tokens) < 3:
                continue
            for index in range(1, len(tokens) - 1):
                left = tokens[index - 1].logprob
                center = tokens[index].logprob
                right = tokens[index + 1].logprob
                curvatures.append(right - 2.0 * center + left)

        if not curvatures:
            raise MetricError("слишком мало соседних токенов для расчёта кривизны")

        absolute = [abs(value) for value in curvatures]
        return MetricResult(
            name=self.name,
            values={
                "mean_abs": mean(absolute),
                "mean_signed": mean(curvatures),
                "std_signed": pstdev(curvatures) if len(curvatures) > 1 else 0.0,
                "triplet_count": len(curvatures),
            },
        )


class BurstinessMetric:
    """Coefficient of variation of sentence-level mean NLL."""

    name = "burstiness"

    def __init__(self, min_sentence_tokens: int = 3) -> None:
        if min_sentence_tokens < 1:
            raise ValueError("min_sentence_tokens must be positive")
        self._min_sentence_tokens = min_sentence_tokens

    def compute(self, scored: ScoredDocument) -> MetricResult:
        stats = sentence_stats(scored, min_tokens=self._min_sentence_tokens)
        if len(stats) < 2:
            raise MetricError(
                "для burstiness нужно минимум два предложения "
                f"с {self._min_sentence_tokens}+ токенами"
            )

        nll_means = [item.nll_mean for item in stats]
        average = mean(nll_means)
        deviation = pstdev(nll_means)
        cv = deviation / average if average > 0 else None
        return MetricResult(
            name=self.name,
            values={
                "cv_nll": cv,
                "mean_sentence_nll": average,
                "std_sentence_nll": deviation,
                "sentence_count": len(stats),
                "min_sentence_tokens": self._min_sentence_tokens,
            },
        )
