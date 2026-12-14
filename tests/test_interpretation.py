from __future__ import annotations

import math

import pytest

from tests.factories import metric_report, scored_document
from wonderful_cure.domain.interpretation import (
    DISCLAIMER,
    SENTENCE_METHOD_VERSION,
    interpret_empirically,
    interpret_sentences,
)
from wonderful_cure.errors import MetricError


def test_interpretation_matches_hand_checked_values() -> None:
    interpretation = interpret_empirically(metric_report())

    assert interpretation.score == pytest.approx(0.57645, abs=1e-4)
    assert interpretation.primary_level_key == "medium"
    assert interpretation.primary_level_label == "средневероятно"
    assert interpretation.components[0].score == pytest.approx(0.58634, abs=1e-4)
    assert interpretation.components[1].score == pytest.approx(0.6860, abs=1e-4)
    assert interpretation.components[2].score == pytest.approx(0.3070, abs=1e-4)
    assert interpretation.components[3].score == pytest.approx(0.5600, abs=1e-4)
    assert interpretation.components[4].score == pytest.approx(0.6664, abs=1e-4)
    assert interpretation.disclaimer == DISCLAIMER


def test_interpretation_weights_sum_to_one() -> None:
    interpretation = interpret_empirically(metric_report())

    assert sum(component.weight for component in interpretation.components) == pytest.approx(1.0)
    assert sum(level.membership for level in interpretation.levels) == pytest.approx(1.0)
    assert sum(component.score * component.weight for component in interpretation.components) == (
        pytest.approx(interpretation.score)
    )


@pytest.mark.parametrize(
    ("perplexity", "expected_direction"),
    [(5.0, 1), (25.0, -1)],
)
def test_lower_perplexity_is_more_ai_like(
    perplexity: float,
    expected_direction: int,
) -> None:
    baseline = interpret_empirically(metric_report(perplexity=10.0))
    changed = interpret_empirically(metric_report(perplexity=perplexity))

    assert (changed.score - baseline.score) * expected_direction > 0.0


def test_fuzzy_levels_are_normalized_for_extreme_scores() -> None:
    low = interpret_empirically(
        metric_report(
            perplexity=100.0,
            entropy_normalized=0.9,
            rank_mean=1000.0,
            top1_rate=0.0,
            burstiness=1.0,
        )
    )
    high = interpret_empirically(
        metric_report(
            perplexity=1.0,
            entropy_normalized=0.0,
            rank_mean=1.0,
            top1_rate=1.0,
            burstiness=0.0,
        )
    )

    assert low.score == 0.0
    assert high.score == 1.0
    assert sum(level.membership for level in low.levels) == pytest.approx(1.0)
    assert sum(level.membership for level in high.levels) == pytest.approx(1.0)
    assert low.primary_level_key == "no_signs"
    assert high.primary_level_key == "very_likely"


def test_interpretation_requires_all_metrics() -> None:
    with pytest.raises(MetricError, match="burstiness"):
        interpret_empirically(
            metric_report(include=frozenset({"perplexity", "entropy", "rank", "curvature"}))
        )


def test_interpretation_requires_normalized_entropy() -> None:
    with pytest.raises(MetricError, match="нормированная энтропия"):
        interpret_empirically(metric_report(entropy_normalized=None))


def test_sentence_interpretation_marks_short_sentences_as_insufficient() -> None:
    scored = scored_document([[math.log(0.5), math.log(0.5), math.log(0.5)]])

    result = interpret_sentences(scored, min_tokens=8)

    assert len(result) == 1
    assert result[0].status == "insufficient_tokens"
    assert result[0].token_count == 3
    assert result[0].score is None
    assert result[0].primary_level_key is None
    assert result[0].levels == ()
    assert result[0].components == ()


def test_sentence_interpretation_scores_long_enough_sentences() -> None:
    scored = scored_document(
        [[math.log(0.5)] * 4],
        ranks=[[1, 2, 5, 10]],
        entropies=[[0.5, 0.5, 0.5, 0.5]],
        vocab_size=100,
    )

    result = interpret_sentences(scored, min_tokens=3)

    assert len(result) == 1
    item = result[0]
    assert item.status == "scored"
    assert item.method_version == SENTENCE_METHOD_VERSION
    assert item.token_count == 4
    assert item.score is not None
    assert 0.0 <= item.score <= 1.0
    assert item.primary_level_key is not None
    assert sum(level.membership for level in item.levels) == pytest.approx(1.0)
    assert sum(component.weight for component in item.components) == pytest.approx(1.0)
    assert [component.key for component in item.components] == [
        "perplexity",
        "entropy",
        "rank_mean",
        "rank_top1",
    ]


def test_sentence_interpretation_rejects_zero_min_tokens() -> None:
    scored = scored_document([[math.log(0.5)]])

    with pytest.raises(ValueError):
        interpret_sentences(scored, min_tokens=0)
