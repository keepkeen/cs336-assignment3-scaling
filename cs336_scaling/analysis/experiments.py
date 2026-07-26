from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, Mapping, Sequence, cast

from pydantic import BaseModel

from cs336_scaling.analysis.configs import build_training_config_for_target
from cs336_scaling.analysis.isoflops import (
    IsoFLOPsOptimum,
    IsoFLOPsScalingLaw,
    dataset_tokens_for_compute,
    fit_isoflops_scaling_law,
)
from cs336_scaling.training.training_config import TrainingConfig


@dataclass(frozen=True)
class CompletedScalingRun:
    experiment_id: int | None
    non_embedding_params: int
    total_train_tokens: int
    final_loss: float
    compute_flops: float
    used_runtime_seconds: float | None = None
    max_runtime_seconds: float | None = None
    training_config: dict[str, object] | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "experiment_id": self.experiment_id,
            "non_embedding_params": self.non_embedding_params,
            "total_train_tokens": self.total_train_tokens,
            "final_loss": self.final_loss,
            "compute_flops": self.compute_flops,
            "used_runtime_seconds": self.used_runtime_seconds,
            "max_runtime_seconds": self.max_runtime_seconds,
            "training_config": self.training_config,
        }


@dataclass(frozen=True)
class FinalEstimate:
    scaling_law: IsoFLOPsScalingLaw
    target_flops: float
    target_seconds: float | None
    estimated_flops_per_second: float | None
    predicted_non_embedding_params: float
    predicted_train_tokens: float
    predicted_loss: float
    training_config: TrainingConfig

    def as_dict(self) -> dict[str, object]:
        return {
            "target_flops": self.target_flops,
            "target_seconds": self.target_seconds,
            "estimated_flops_per_second": self.estimated_flops_per_second,
            "predicted_non_embedding_params": self.predicted_non_embedding_params,
            "predicted_train_tokens": self.predicted_train_tokens,
            "predicted_loss": self.predicted_loss,
            "training_config": self.training_config.model_dump(mode="json"),
            "scaling_law": self.scaling_law.as_dict(),
        }


def completed_runs_from_api_payload(
    payload: Iterable[object],
) -> tuple[CompletedScalingRun, ...]:
    runs = []
    for item in payload:
        record = _to_mapping(item)
        status = _to_mapping(record["status"])
        if status.get("status_type") != "completed":
            continue
        val_losses = status.get("val_losses")
        if not isinstance(val_losses, Sequence) or len(val_losses) == 0:
            continue

        training_config_payload = _to_mapping(record["training_config"])
        training_config = TrainingConfig.model_validate(training_config_payload)
        params = non_embedding_params_from_training_config(training_config)
        tokens = training_config.total_train_tokens
        runs.append(
            CompletedScalingRun(
                experiment_id=_optional_int(record, "experiment_id"),
                non_embedding_params=params,
                total_train_tokens=tokens,
                final_loss=_coerce_float(val_losses[-1], "final validation loss"),
                compute_flops=training_compute_flops(params, tokens),
                used_runtime_seconds=_optional_float(status, "used_runtime_seconds"),
                max_runtime_seconds=training_config.max_runtime_seconds,
                training_config=training_config.model_dump(mode="json"),
            )
        )
    return tuple(runs)


def load_completed_runs(
    path: str | Path,
    *,
    input_format: str = "auto",
) -> tuple[CompletedScalingRun, ...]:
    with Path(path).open() as f:
        payload = json.load(f)

    if input_format == "auto":
        input_format = _detect_input_format(payload)

    if input_format == "api":
        return completed_runs_from_api_payload(payload)
    if input_format == "completed-runs":
        return tuple(_completed_run_from_mapping(record) for record in payload)
    if input_format == "isoflops":
        return tuple(_completed_run_from_isoflops(record) for record in payload)
    raise ValueError(f"unsupported input_format: {input_format}")


def fit_scaling_from_completed_runs(
    runs: Iterable[CompletedScalingRun],
    *,
    target_b200_hours: float | None = 48.0,
    target_flops: float | None = None,
    compute_group_relative_tolerance: float = 0.02,
) -> FinalEstimate:
    run_tuple = tuple(runs)
    if len(run_tuple) < 3:
        raise ValueError("at least three completed runs are required")

    estimated_flops_per_second = None
    target_seconds = None
    if target_flops is None:
        if target_b200_hours is None:
            raise ValueError("target_b200_hours or target_flops must be supplied")
        target_seconds = target_b200_hours * 60.0 * 60.0
        estimated_flops_per_second = estimate_flops_per_second(run_tuple)
        target_flops = target_seconds * estimated_flops_per_second

    optima = select_compute_group_optima(
        run_tuple,
        relative_tolerance=compute_group_relative_tolerance,
    )
    scaling_law = fit_isoflops_scaling_law(optima)
    predicted_params = scaling_law.predict_parameters(target_flops)
    predicted_tokens = scaling_law.predict_dataset_tokens(target_flops)
    predicted_loss = scaling_law.predict_loss(target_flops)
    training_config = build_training_config_for_target(
        target_non_embedding_params=predicted_params,
        target_train_tokens=predicted_tokens,
        max_runtime_seconds=target_seconds or 48 * 60 * 60,
    )
    return FinalEstimate(
        scaling_law=scaling_law,
        target_flops=target_flops,
        target_seconds=target_seconds,
        estimated_flops_per_second=estimated_flops_per_second,
        predicted_non_embedding_params=predicted_params,
        predicted_train_tokens=predicted_tokens,
        predicted_loss=predicted_loss,
        training_config=training_config,
    )


def select_compute_group_optima(
    runs: Iterable[CompletedScalingRun],
    *,
    relative_tolerance: float = 0.02,
) -> tuple[IsoFLOPsOptimum, ...]:
    sorted_runs = sorted(runs, key=lambda run: run.compute_flops)
    if not sorted_runs:
        raise ValueError("at least one run is required")

    groups: list[list[CompletedScalingRun]] = []
    for run in sorted_runs:
        if not groups:
            groups.append([run])
            continue
        group_center = _geometric_mean([item.compute_flops for item in groups[-1]])
        if abs(run.compute_flops - group_center) / group_center <= relative_tolerance:
            groups[-1].append(run)
        else:
            groups.append([run])

    optima = []
    for group in groups:
        best = min(group, key=lambda run: run.final_loss)
        compute_budget = _geometric_mean([item.compute_flops for item in group])
        optima.append(
            IsoFLOPsOptimum(
                compute_budget=compute_budget,
                parameters=best.non_embedding_params,
                dataset_tokens=dataset_tokens_for_compute(
                    compute_budget,
                    best.non_embedding_params,
                ),
                final_loss=best.final_loss,
            )
        )
    if len(optima) < 3:
        raise ValueError(
            "at least three compute groups are required; design experiments at "
            "multiple compute budgets or lower the grouping tolerance"
        )
    return tuple(optima)


def estimate_flops_per_second(runs: Iterable[CompletedScalingRun]) -> float:
    rates = [
        run.compute_flops / run.used_runtime_seconds
        for run in runs
        if run.used_runtime_seconds is not None and run.used_runtime_seconds > 0
    ]
    if not rates:
        raise ValueError(
            "target_flops was not provided and no completed run has used runtime"
        )
    return median(rates)


def non_embedding_params_from_training_config(
    training_config: TrainingConfig,
) -> int:
    architecture = training_config.architecture_config
    return 12 * architecture.num_hidden_layers * architecture.hidden_size**2


def training_compute_flops(
    non_embedding_param_count: int,
    total_train_tokens: int | float,
) -> float:
    if non_embedding_param_count <= 0 or total_train_tokens <= 0:
        raise ValueError("parameters and tokens must be positive")
    return 6.0 * non_embedding_param_count * total_train_tokens


def _completed_run_from_mapping(record: Mapping[str, object]) -> CompletedScalingRun:
    params = _required_int(record, "non_embedding_params")
    tokens = _required_int(record, "total_train_tokens")
    compute_flops_value = record.get("compute_flops")
    compute_flops = (
        training_compute_flops(params, tokens)
        if compute_flops_value is None
        else _coerce_float(compute_flops_value, "compute_flops")
    )
    training_config_value = record.get("training_config")
    return CompletedScalingRun(
        experiment_id=_optional_int(record, "experiment_id"),
        non_embedding_params=params,
        total_train_tokens=tokens,
        final_loss=_required_float(record, "final_loss"),
        compute_flops=compute_flops,
        used_runtime_seconds=_optional_float(record, "used_runtime_seconds"),
        max_runtime_seconds=_optional_float(record, "max_runtime_seconds"),
        training_config=cast(dict[str, object], training_config_value)
        if isinstance(training_config_value, dict)
        else None,
    )


def _completed_run_from_isoflops(record: Mapping[str, object]) -> CompletedScalingRun:
    params = _required_int(record, "parameters")
    compute_budget = _required_float(record, "compute_budget")
    tokens = int(round(dataset_tokens_for_compute(compute_budget, params)))
    return CompletedScalingRun(
        experiment_id=None,
        non_embedding_params=params,
        total_train_tokens=tokens,
        final_loss=_required_float(record, "final_loss"),
        compute_flops=compute_budget,
    )


def _detect_input_format(payload: object) -> str:
    if not isinstance(payload, list) or not payload:
        raise ValueError("input must be a non-empty JSON array")
    first = payload[0]
    if not isinstance(first, dict):
        raise ValueError("input records must be JSON objects")
    if {"parameters", "compute_budget", "final_loss"} <= first.keys():
        return "isoflops"
    if {"non_embedding_params", "total_train_tokens", "final_loss"} <= first.keys():
        return "completed-runs"
    if {"training_config", "status"} <= first.keys():
        return "api"
    raise ValueError("could not detect input format")


def _to_mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return cast(Mapping[str, object], value)
    if isinstance(value, BaseModel):
        return cast(Mapping[str, object], value.model_dump(mode="json"))
    raise TypeError(f"expected mapping-like object, got {type(value).__name__}")


def _geometric_mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot compute geometric mean of empty sequence")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _required_int(record: Mapping[str, object], key: str) -> int:
    if key not in record:
        raise KeyError(key)
    return _coerce_int(record[key], key)


def _optional_int(record: Mapping[str, object], key: str) -> int | None:
    value = record.get(key)
    return None if value is None else _coerce_int(value, key)


def _coerce_int(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be an integer, got bool")
    if isinstance(value, int | float | str):
        return int(value)
    raise TypeError(f"{label} must be an integer-like value")


def _required_float(record: Mapping[str, object], key: str) -> float:
    if key not in record:
        raise KeyError(key)
    return _coerce_float(record[key], key)


def _optional_float(record: Mapping[str, object], key: str) -> float | None:
    value = record.get(key)
    return None if value is None else _coerce_float(value, key)


def _coerce_float(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be numeric, got bool")
    if isinstance(value, int | float | str):
        return float(value)
    raise TypeError(f"{label} must be a numeric value")
