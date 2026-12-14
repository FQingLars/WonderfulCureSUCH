from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from tests.factories import document_with_sentences
from wonderful_cure.config import ModelConfig
from wonderful_cure.errors import ModelNotAvailableError, ScoringError
from wonderful_cure.infrastructure import hf_scorer
from wonderful_cure.infrastructure.hf_scorer import (
    HfTokenScorer,
    _entropy_from_log_probs,
    _iter_windows,
    _resolve_device,
    _resolve_dtype,
    _sentence_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TINY_MODEL = PROJECT_ROOT / "models" / "sshleifer--tiny-gpt2" / "main"


def test_window_plan_covers_each_token_once() -> None:
    windows = list(_iter_windows(n_tokens=10, window_size=4, stride=2))

    assert [
        (window.start, window.end, window.score_start, window.score_end) for window in windows
    ] == [
        (0, 4, 0, 4),
        (2, 6, 4, 6),
        (4, 8, 6, 8),
        (6, 10, 8, 10),
    ]
    scored = [
        position for window in windows for position in range(window.score_start, window.score_end)
    ]
    assert scored == list(range(10))


def test_window_plan_handles_document_shorter_than_window() -> None:
    windows = list(_iter_windows(n_tokens=3, window_size=5, stride=2))

    assert len(windows) == 1
    assert (windows[0].start, windows[0].end) == (0, 3)
    assert (windows[0].score_start, windows[0].score_end) == (0, 3)


@pytest.mark.parametrize(
    ("n_tokens", "window_size", "stride"),
    [(10, 1, 1), (10, 4, 0), (10, 4, 4), (10, 4, 5)],
)
def test_window_plan_rejects_invalid_parameters(
    n_tokens: int,
    window_size: int,
    stride: int,
) -> None:
    with pytest.raises(ScoringError):
        list(_iter_windows(n_tokens, window_size, stride))


def test_sentence_index_uses_token_start_offset() -> None:
    starts = [0, 10, 20]

    assert _sentence_index(starts, 0) == 0
    assert _sentence_index(starts, 9) == 0
    assert _sentence_index(starts, 10) == 1
    assert _sentence_index(starts, 19) == 1
    assert _sentence_index(starts, 20) == 2
    assert _sentence_index(starts, 100) == 2
    assert _sentence_index([], 5) is None


def test_device_and_dtype_resolution_for_explicit_cpu() -> None:
    assert _resolve_device("cpu") == torch.device("cpu")
    assert _resolve_dtype("float32", torch.device("cpu")) == torch.float32
    assert _resolve_dtype("float16", torch.device("cpu")) == torch.float16


def test_auto_dtype_uses_bfloat16_on_supported_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hf_scorer, "_cpu_supports_bfloat16", lambda: True)

    assert _resolve_dtype("auto", torch.device("cpu")) == torch.bfloat16


def test_auto_dtype_falls_back_to_float32_on_unsupported_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hf_scorer, "_cpu_supports_bfloat16", lambda: False)

    assert _resolve_dtype("auto", torch.device("cpu")) == torch.float32


def test_entropy_treats_impossible_tokens_as_zero_contribution() -> None:
    log_probs = torch.tensor([math.log(0.25), math.log(0.75), -math.inf])

    entropy = _entropy_from_log_probs(log_probs)

    expected = -0.25 * math.log(0.25) - 0.75 * math.log(0.75)
    assert entropy == pytest.approx(expected)


def test_scorer_fails_fast_when_local_model_is_absent(tmp_path: Path) -> None:
    config = ModelConfig(
        name="missing/model",
        local_dir=tmp_path,
        local_files_only=True,
        device="cpu",
        dtype="float32",
        max_context_tokens=8,
        stride_tokens=2,
    )
    scorer = HfTokenScorer(config)

    with pytest.raises(ModelNotAvailableError, match="не найдена"):
        scorer.score(document_with_sentences(["Hello world."]))


@pytest.mark.slow
@pytest.mark.skipif(not TINY_MODEL.is_dir(), reason="tiny GPT-2 is not downloaded")
def test_tiny_model_scores_real_document() -> None:
    document = document_with_sentences(["Hello world.", "This is a test."])
    config = ModelConfig(
        name="sshleifer/tiny-gpt2",
        local_dir=PROJECT_ROOT / "models",
        local_files_only=True,
        device="cpu",
        dtype="float32",
        max_context_tokens=32,
        stride_tokens=8,
    )

    scored = HfTokenScorer(config).score(document)

    assert scored.model.context_window == 32
    assert scored.model.window_stride == 8
    assert scored.window_count >= 1
    assert scored.tokens
    for token in scored.tokens:
        assert math.isfinite(token.logprob)
        assert token.logprob <= 0.0
        assert token.rank >= 1
        assert token.entropy >= 0.0
        assert token.sentence_index in (0, 1)
