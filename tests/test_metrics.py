from __future__ import annotations

import math
from dataclasses import replace

import pytest

from tests.factories import scored_document
from wonderful_cure.application.ports import Metric
from wonderful_cure.domain.metrics import (
    BurstinessMetric,
    CurvatureMetric,
    EntropyMetric,
    PerplexityMetric,
    RankMetric,
    sentence_stats,
    tokens_by_sentence,
)
from wonderful_cure.errors import MetricError


def test_perplexity_matches_manual_value() -> None:
    scored = scored_document([[-0.1, -0.2, -0.3, -0.4]])

    values = PerplexityMetric().compute(scored).values

    assert values["token_count"] == 4
    assert values["nll_mean"] == pytest.approx(0.25)
    assert values["value"] == pytest.approx(math.exp(0.25))


def test_entropy_is_averaged_and_normalized_by_vocab() -> None:
    scored = scored_document(
        [[-0.1, -0.2, -0.3]],
        entropies=[[0.5, 1.0, 1.5]],
        vocab_size=100,
    )

    values = EntropyMetric().compute(scored).values

    assert values["token_count"] == 3
    assert values["mean"] == pytest.approx(1.0)
    assert values["normalized"] == pytest.approx(1.0 / math.log(100))
    assert values["vocab_size"] == 100


def test_entropy_is_not_normalized_for_single_token_vocab() -> None:
    scored = scored_document([[-0.1]], entropies=[[1.0]], vocab_size=1)

    values = EntropyMetric().compute(scored).values

    assert values["normalized"] is None


def test_rank_reports_mean_median_and_top_k_rates() -> None:
    scored = scored_document(
        [[-0.1, -0.2, -0.3, -0.4]],
        ranks=[[1, 10, 100, 101]],
    )

    values = RankMetric().compute(scored).values

    assert values["token_count"] == 4
    assert values["mean"] == pytest.approx(53.0)
    assert values["median"] == pytest.approx(55.0)
    assert values["top1_rate"] == pytest.approx(0.25)
    assert values["top10_rate"] == pytest.approx(0.5)
    assert values["top100_rate"] == pytest.approx(0.75)


def test_rank_rejects_empty_or_non_positive_top_k() -> None:
    with pytest.raises(ValueError):
        RankMetric(top_k=())
    with pytest.raises(ValueError):
        RankMetric(top_k=(1, 0))


def test_curvature_is_second_difference_within_each_sentence() -> None:
    scored = scored_document([[-0.1, -0.3, -0.6], [-0.2, -0.4, -0.5]])

    values = CurvatureMetric().compute(scored).values

    assert values["triplet_count"] == 2
    assert values["mean_signed"] == pytest.approx(0.0)
    assert values["mean_abs"] == pytest.approx(0.1)
    assert values["std_signed"] == pytest.approx(0.1)


def test_curvature_requires_a_sentence_with_three_tokens() -> None:
    scored = scored_document([[-0.1, -0.2]])

    with pytest.raises(MetricError, match="кривизн"):
        CurvatureMetric().compute(scored)


def test_burstiness_is_coefficient_of_variation_of_sentence_nll() -> None:
    scored = scored_document([[-1.0, -1.0, -1.0], [-3.0, -3.0, -3.0]])

    values = BurstinessMetric().compute(scored).values

    assert values["cv_nll"] == pytest.approx(0.5)
    assert values["mean_sentence_nll"] == pytest.approx(2.0)
    assert values["std_sentence_nll"] == pytest.approx(1.0)
    assert values["sentence_count"] == 2
    assert values["min_sentence_tokens"] == 3


def test_burstiness_requires_two_eligible_sentences() -> None:
    scored = scored_document([[-1.0, -1.0, -1.0]])

    with pytest.raises(MetricError, match="burstiness"):
        BurstinessMetric().compute(scored)


def test_burstiness_rejects_non_positive_min_tokens() -> None:
    with pytest.raises(ValueError):
        BurstinessMetric(min_sentence_tokens=0)


def test_sentence_stats_filters_short_sentences() -> None:
    scored = scored_document([[-1.0, -1.0, -1.0], [-2.0, -2.0]])

    stats = sentence_stats(scored, min_tokens=3)

    assert len(stats) == 1
    assert stats[0].index == 0
    assert stats[0].token_count == 3
    assert stats[0].nll_mean == pytest.approx(1.0)
    assert stats[0].perplexity == pytest.approx(math.e)

    all_stats = sentence_stats(scored, min_tokens=1)
    assert len(all_stats) == 2
    assert all_stats[1].nll_mean == pytest.approx(2.0)
    assert all_stats[1].perplexity == pytest.approx(math.exp(2.0))


def test_sentence_stats_rejects_non_positive_min_tokens() -> None:
    scored = scored_document([[-1.0]])

    with pytest.raises(ValueError):
        sentence_stats(scored, min_tokens=0)


def test_tokens_by_sentence_ignores_tokens_without_sentence() -> None:
    scored = scored_document([[-1.0, -2.0]])
    tokens = list(scored.tokens)
    tokens[1] = replace(tokens[1], sentence_index=None)
    scored = replace(scored, tokens=tuple(tokens))

    grouped = tokens_by_sentence(scored)

    assert list(grouped) == [0]
    assert [token.index for token in grouped[0]] == [0]


@pytest.mark.parametrize(
    "metric",
    [
        PerplexityMetric(),
        EntropyMetric(),
        RankMetric(),
        CurvatureMetric(),
        BurstinessMetric(),
    ],
)
def test_metrics_reject_empty_scores(metric: Metric) -> None:
    scored = scored_document([[]])

    with pytest.raises(MetricError):
        metric.compute(scored)
