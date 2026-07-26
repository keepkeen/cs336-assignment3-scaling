from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal

from cs336_scaling.training.model.config import BasicTransformerConfig
from cs336_scaling.training.optimizer import AdamWConfig, WarmupCosineDecay
from cs336_scaling.training.training_config import TrainingConfig


@dataclass(frozen=True)
class ArchitectureCandidate:
    num_hidden_layers: int
    hidden_size: int
    head_dim: int
    num_attention_heads: int
    intermediate_size: int
    non_embedding_params: int
    relative_error: float

    def to_transformer_config(
        self,
        *,
        dtype: Literal["float32", "bfloat16"] = "bfloat16",
        vocab_size: int = 32_000,
    ) -> BasicTransformerConfig:
        return BasicTransformerConfig(
            attention_bias=False,
            head_dim=self.head_dim,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_attention_heads=self.num_attention_heads,
            num_hidden_layers=self.num_hidden_layers,
            num_key_value_heads=self.num_attention_heads,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000,
            tie_word_embeddings=False,
            dtype=dtype,
            vocab_size=vocab_size,
        )


def non_embedding_params(num_hidden_layers: int, hidden_size: int) -> int:
    if num_hidden_layers <= 0 or hidden_size <= 0:
        raise ValueError("num_hidden_layers and hidden_size must be positive")
    return 12 * num_hidden_layers * hidden_size**2


def quantize_train_tokens(
    target_tokens: float,
    *,
    train_batch_size: int,
    seq_len: int = TrainingConfig.seq_len,
    n_evals: int = 16,
    max_tokens: int = 500_000_000_000,
) -> int:
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    unit = seq_len * train_batch_size * n_evals
    rounded = max(unit, int(round(target_tokens / unit)) * unit)
    if rounded > max_tokens:
        rounded = (max_tokens // unit) * unit
    if rounded <= 0:
        raise ValueError("target_tokens is too small after quantization")
    return rounded


def select_architecture_for_params(
    target_non_embedding_params: float,
    *,
    layer_counts: Iterable[int] = tuple(range(4, 81)),
    head_dims: Iterable[int] = (64, 128),
    hidden_multiple: int = 64,
) -> ArchitectureCandidate:
    if target_non_embedding_params <= 0:
        raise ValueError("target_non_embedding_params must be positive")

    best: ArchitectureCandidate | None = None
    for num_layers in layer_counts:
        ideal_hidden = math.sqrt(target_non_embedding_params / (12 * num_layers))
        for head_dim in head_dims:
            hidden_size = _round_to_multiple(
                ideal_hidden, math.lcm(hidden_multiple, head_dim)
            )
            if hidden_size < head_dim:
                hidden_size = head_dim
            num_heads = hidden_size // head_dim
            if num_heads <= 0:
                continue
            params = non_embedding_params(num_layers, hidden_size)
            candidate = ArchitectureCandidate(
                num_hidden_layers=num_layers,
                hidden_size=hidden_size,
                head_dim=head_dim,
                num_attention_heads=num_heads,
                intermediate_size=_intermediate_size(hidden_size),
                non_embedding_params=params,
                relative_error=abs(params - target_non_embedding_params)
                / target_non_embedding_params,
            )
            if best is None or _candidate_sort_key(candidate) < _candidate_sort_key(
                best
            ):
                best = candidate

    if best is None:
        raise ValueError("could not construct an architecture candidate")
    return best


def build_training_config_for_target(
    *,
    target_non_embedding_params: float,
    target_train_tokens: float,
    max_runtime_seconds: float,
    train_batch_size: int = 128,
    val_batch_size: int = 32,
    n_evals: int = 16,
    model_seed: int = 0,
    peak_lr: float | None = None,
) -> TrainingConfig:
    architecture = select_architecture_for_params(target_non_embedding_params)
    total_train_tokens = quantize_train_tokens(
        target_train_tokens,
        train_batch_size=train_batch_size,
        n_evals=n_evals,
    )
    if peak_lr is None:
        peak_lr = _heuristic_peak_lr(architecture.non_embedding_params)

    return TrainingConfig(
        architecture_config=architecture.to_transformer_config(),
        optimizer_config=AdamWConfig(
            lr_scheduler=WarmupCosineDecay(
                peak_value=peak_lr,
                final_lr_frac=0.1,
                warmup_frac=0.05,
                init_value=0.0,
            ),
            weight_decay=1e-2,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            eps_root=1e-8,
            grad_clip_norm=1.0,
        ),
        train_batch_size=train_batch_size,
        val_batch_size=val_batch_size,
        n_evals=n_evals,
        total_train_tokens=total_train_tokens,
        max_runtime_seconds=max_runtime_seconds,
        model_seed=model_seed,
    )


def _candidate_sort_key(candidate: ArchitectureCandidate) -> tuple[float, int, int]:
    return (
        candidate.relative_error,
        abs(candidate.num_attention_heads - 32),
        candidate.num_hidden_layers,
    )


def _heuristic_peak_lr(non_embedding_param_count: int) -> float:
    reference_params = non_embedding_params(num_hidden_layers=9, hidden_size=448)
    scaled = 3e-4 * (non_embedding_param_count / reference_params) ** -0.15
    return min(8e-4, max(1e-4, scaled))


def _intermediate_size(hidden_size: int) -> int:
    return max(hidden_size, _round_up_to_multiple(8 * hidden_size / 3, 256))


def _round_to_multiple(value: float, multiple: int) -> int:
    return int(max(multiple, round(value / multiple) * multiple))


def _round_up_to_multiple(value: float, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)
