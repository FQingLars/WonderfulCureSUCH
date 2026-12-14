"""Hugging Face causal-LM scorer: one pass, full logprobs, ranks and entropy."""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from wonderful_cure.config import ModelConfig
from wonderful_cure.domain.models import Document, ModelInfo, ScoredDocument, TokenScore
from wonderful_cure.errors import ModelError, ScoringError, TokenizerError
from wonderful_cure.infrastructure.model_store import LocalModelStore

logger = logging.getLogger(__name__)

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cpu_supports_bfloat16() -> bool:
    """Whether the CPU has native BF16 kernels (AVX512-BF16)."""

    check = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
    return bool(check()) if callable(check) else False


def _resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    if dtype != "auto":
        return _DTYPE_MAP[dtype]
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "cpu" and _cpu_supports_bfloat16():
        return torch.bfloat16
    return torch.float32


def _entropy_from_log_probs(log_probs: torch.Tensor) -> float:
    """Entropy with the convention ``0 * log(0) = 0`` for impossible tokens."""

    return float(torch.special.entr(log_probs.exp()).sum().item())


@dataclass(frozen=True, slots=True)
class _Window:
    start: int
    end: int
    score_start: int
    score_end: int


def _iter_windows(n_tokens: int, window_size: int, stride: int) -> Iterator[_Window]:
    if window_size < 2:
        raise ScoringError("размер окна должен быть не меньше 2 токенов")
    if not 0 < stride < window_size:
        raise ScoringError("stride должен быть больше 0 и меньше размера окна")

    step = window_size - stride
    start = 0
    first = True
    while start < n_tokens:
        end = min(start + window_size, n_tokens)
        score_start = 0 if first else start + stride
        if score_start < end:
            yield _Window(
                start=start,
                end=end,
                score_start=score_start,
                score_end=end,
            )
        first = False
        if end >= n_tokens:
            break
        start += step


def _sentence_index(sentence_starts: Sequence[int], offset: int) -> int | None:
    if not sentence_starts:
        return None
    index = bisect_right(sentence_starts, offset) - 1
    return max(index, 0)


class HfTokenScorer:
    """Score a document with a local Hugging Face causal language model.

    The model is loaded lazily from ``models/<repo>/<revision>``. Every content
    token is scored exactly once; windows provide left context for long texts.
    """

    def __init__(self, config: ModelConfig, store: LocalModelStore | None = None) -> None:
        self._config = config
        self._store = store or LocalModelStore(config.local_dir)
        self._device = _resolve_device(config.device)
        self._dtype = _resolve_dtype(config.dtype, self._device)
        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._info: ModelInfo | None = None

    def _load(self) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer

        local_path = self._store.ensure(
            self._config.name,
            self._config.revision,
            local_files_only=self._config.local_files_only,
        )
        logger.info("Загружаю модель %s из %s", self._config.name, local_path)

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(local_path),
                use_fast=True,
                trust_remote_code=self._config.trust_remote_code,
            )
        except Exception as exc:
            raise TokenizerError(f"не удалось загрузить токенизатор {local_path}: {exc}") from exc

        if not getattr(tokenizer, "is_fast", False):
            raise TokenizerError(
                "нужен быстрый токенизатор Hugging Face с offset mapping; "
                f"для {self._config.name} он недоступен"
            )

        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(local_path),
                dtype=self._dtype,
                trust_remote_code=self._config.trust_remote_code,
            )
        except Exception as exc:
            raise ModelError(f"не удалось загрузить модель {local_path}: {exc}") from exc

        torch.nn.Module.to(model, self._device)
        torch.nn.Module.eval(model)

        window_size = self._resolve_window_size(model, tokenizer)
        stride = self._config.stride_tokens
        if stride >= window_size:
            raise ModelError(
                f"stride_tokens={stride} должен быть меньше окна модели ({window_size})"
            )

        vocab_size = int(getattr(model.config, "vocab_size", len(tokenizer)))
        self._model = model
        self._tokenizer = tokenizer
        self._info = ModelInfo(
            name=self._config.name,
            revision=self._config.revision,
            local_path=str(local_path),
            device=str(self._device),
            dtype=str(self._dtype).replace("torch.", ""),
            context_window=window_size,
            window_stride=stride,
            vocab_size=vocab_size,
        )
        logger.info(
            "Модель готова: %s, устройство %s, окно %d, stride %d",
            self._config.name,
            self._device,
            window_size,
            stride,
        )
        return model, tokenizer

    def _resolve_window_size(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
    ) -> int:
        configured = self._config.max_context_tokens
        candidates: list[int] = []
        max_positions = getattr(model.config, "max_position_embeddings", None)
        if isinstance(max_positions, int) and 0 < max_positions < 1_000_000:
            candidates.append(max_positions)
        tokenizer_max = getattr(tokenizer, "model_max_length", None)
        if isinstance(tokenizer_max, int) and 0 < tokenizer_max < 1_000_000:
            candidates.append(tokenizer_max)

        model_max = min(candidates) if candidates else configured
        return max(2, min(configured, model_max))

    def score(self, document: Document) -> ScoredDocument:
        model, tokenizer = self._load()
        if self._info is None:
            raise ScoringError("модель не инициализирована")

        try:
            encoded = tokenizer(
                document.text,
                add_special_tokens=True,
                return_offsets_mapping=True,
                return_tensors="pt",
                truncation=False,
            )
        except Exception as exc:
            raise TokenizerError(f"не удалось токенизировать документ: {exc}") from exc

        input_ids = encoded["input_ids"][0]
        offsets = encoded["offset_mapping"][0].tolist()
        attention_mask = encoded.get("attention_mask")
        n_tokens = int(input_ids.shape[0])
        if n_tokens < 2:
            raise ScoringError("документ слишком короткий для языковой модели")

        special_mask = tokenizer.get_special_tokens_mask(
            input_ids.tolist(),
            already_has_special_tokens=True,
        )
        sentence_starts = [sentence.start for sentence in document.sentences]
        token_scores: list[TokenScore] = []
        window_count = 0

        logger.info(
            "Скоринг %d токенов, окно %d, stride %d",
            n_tokens,
            self._info.context_window,
            self._info.window_stride,
        )

        with torch.inference_mode():
            for window in _iter_windows(
                n_tokens,
                self._info.context_window,
                self._info.window_stride,
            ):
                window_count += 1
                window_ids = input_ids[window.start : window.end].unsqueeze(0).to(self._device)
                window_mask = None
                if attention_mask is not None:
                    window_mask = (
                        attention_mask[0, window.start : window.end].unsqueeze(0).to(self._device)
                    )

                outputs = model(input_ids=window_ids, attention_mask=window_mask)
                logits = outputs.logits[0]
                if logits.ndim != 2:
                    raise ScoringError(f"ожидались logits [tokens, vocab], получено {logits.shape}")

                for position in range(window.score_start, window.score_end):
                    previous = position - window.start - 1
                    if previous < 0 or special_mask[position]:
                        continue

                    start, end = offsets[position]
                    if end <= start:
                        continue

                    target_id = int(input_ids[position])
                    row = logits[previous].float()
                    log_probs = torch.log_softmax(row, dim=-1)
                    target_logprob = float(log_probs[target_id].item())
                    entropy = _entropy_from_log_probs(log_probs)
                    target_logit = row[target_id]
                    rank = int((row > target_logit).sum().item()) + 1

                    token_scores.append(
                        TokenScore(
                            index=position,
                            token_id=target_id,
                            text=document.text[start:end],
                            start=int(start),
                            end=int(end),
                            sentence_index=_sentence_index(sentence_starts, int(start)),
                            logprob=target_logprob,
                            rank=rank,
                            entropy=entropy,
                        )
                    )

        if not token_scores:
            raise ScoringError("модель не вернула ни одного токена для оценки")

        logger.info("Скоринг завершён: %d токенов, %d окон", len(token_scores), window_count)
        return ScoredDocument(
            document=document,
            tokens=tuple(token_scores),
            model=self._info,
            window_count=window_count,
        )
