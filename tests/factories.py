"""Deterministic domain objects for tests."""

from __future__ import annotations

from collections.abc import Sequence

from wonderful_cure.domain.models import (
    AnalysisReport,
    Document,
    DocumentInfo,
    MetricResult,
    ModelInfo,
    ScoredDocument,
    Sentence,
    TokenScore,
)


def model_info(vocab_size: int = 100) -> ModelInfo:
    return ModelInfo(
        name="test/model",
        revision="main",
        local_path="models/test--model/main",
        device="cpu",
        dtype="float32",
        context_window=64,
        window_stride=16,
        vocab_size=vocab_size,
    )


def document_with_sentences(sentence_texts: Sequence[str]) -> Document:
    text = " ".join(sentence_texts)
    sentences: list[Sentence] = []
    cursor = 0
    for index, sentence_text in enumerate(sentence_texts):
        start = text.index(sentence_text, cursor)
        end = start + len(sentence_text)
        sentences.append(Sentence(index=index, start=start, end=end, text=sentence_text))
        cursor = end
    return Document(
        text=text,
        sentences=tuple(sentences),
        source="test.txt",
        format="txt",
    )


def scored_document(
    sentence_logprobs: Sequence[Sequence[float]],
    *,
    ranks: Sequence[Sequence[int]] | None = None,
    entropies: Sequence[Sequence[float]] | None = None,
    vocab_size: int = 100,
) -> ScoredDocument:
    sentence_texts = [f"Предложение {index}." for index in range(len(sentence_logprobs))]
    document = document_with_sentences(sentence_texts)

    tokens: list[TokenScore] = []
    token_index = 0
    for sentence_index, logprobs in enumerate(sentence_logprobs):
        sentence_ranks = ranks[sentence_index] if ranks is not None else [1] * len(logprobs)
        sentence_entropies = (
            entropies[sentence_index] if entropies is not None else [0.0] * len(logprobs)
        )
        if len(sentence_ranks) != len(logprobs) or len(sentence_entropies) != len(logprobs):
            raise ValueError("ranks and entropies must match logprobs shape")

        for logprob, rank, entropy in zip(
            logprobs, sentence_ranks, sentence_entropies, strict=True
        ):
            tokens.append(
                TokenScore(
                    index=token_index,
                    token_id=token_index,
                    text="token",
                    start=token_index,
                    end=token_index + 1,
                    sentence_index=sentence_index,
                    logprob=logprob,
                    rank=rank,
                    entropy=entropy,
                )
            )
            token_index += 1

    return ScoredDocument(
        document=document,
        tokens=tuple(tokens),
        model=model_info(vocab_size),
        window_count=1,
    )


def metric_report(
    *,
    perplexity: float = 10.4921,
    nll_mean: float = 2.3506,
    entropy_normalized: float | None = 0.1942,
    rank_mean: float = 150.39,
    top1_rate: float = 0.524,
    burstiness: float = 0.3668,
    include: frozenset[str] | None = None,
) -> AnalysisReport:
    metrics = (
        MetricResult(
            name="perplexity",
            values={
                "value": perplexity,
                "nll_mean": nll_mean,
                "token_count": 28830,
            },
        ),
        MetricResult(
            name="entropy",
            values={
                "mean": 2.3167,
                "normalized": entropy_normalized,
                "token_count": 28830,
                "vocab_size": 151936,
            },
        ),
        MetricResult(
            name="rank",
            values={
                "mean": rank_mean,
                "median": 1.0,
                "top1_rate": top1_rate,
                "top10_rate": 0.788,
                "top100_rate": 0.928,
                "token_count": 28830,
            },
        ),
        MetricResult(
            name="curvature",
            values={
                "mean_abs": 4.7209,
                "mean_signed": -0.0407,
                "std_signed": 5.5,
                "triplet_count": 27646,
            },
        ),
        MetricResult(
            name="burstiness",
            values={
                "cv_nll": burstiness,
                "mean_sentence_nll": 2.35,
                "std_sentence_nll": 0.86,
                "sentence_count": 590,
                "min_sentence_tokens": 3,
            },
        ),
    )
    if include is not None:
        metrics = tuple(metric for metric in metrics if metric.name in include)

    return AnalysisReport(
        schema_version=2,
        tool_version="0.1.0",
        document=DocumentInfo(
            source="work.pdf",
            format="pdf",
            characters=80578,
            sentences=592,
        ),
        model=model_info(vocab_size=151936),
        metrics=metrics,
        sentence_stats=(),
        warnings=(),
    )
