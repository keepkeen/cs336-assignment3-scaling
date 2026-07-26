from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from cs336_scaling.analysis.power_law import (
    LossPowerLawFit,
    PowerLawFit,
    fit_loss_power_law,
    fit_power_law,
)


@dataclass(frozen=True)
class IsoFLOPsRun:
    parameters: int
    compute_budget: float
    final_loss: float

    @property
    def dataset_tokens(self) -> float:
        return dataset_tokens_for_compute(self.compute_budget, self.parameters)


@dataclass(frozen=True)
class IsoFLOPsOptimum:
    compute_budget: float
    parameters: int
    dataset_tokens: float
    final_loss: float

    @classmethod
    def from_run(cls, run: IsoFLOPsRun) -> "IsoFLOPsOptimum":
        return cls(
            compute_budget=run.compute_budget,
            parameters=run.parameters,
            dataset_tokens=run.dataset_tokens,
            final_loss=run.final_loss,
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "compute_budget": self.compute_budget,
            "parameters": self.parameters,
            "dataset_tokens": self.dataset_tokens,
            "final_loss": self.final_loss,
        }


@dataclass(frozen=True)
class IsoFLOPsScalingLaw:
    parameter_fit: PowerLawFit
    dataset_fit: PowerLawFit
    loss_fit: LossPowerLawFit
    optima: tuple[IsoFLOPsOptimum, ...]

    def predict_parameters(self, compute_budget: float) -> float:
        return self.parameter_fit.predict(compute_budget)

    def predict_dataset_tokens(self, compute_budget: float) -> float:
        return self.dataset_fit.predict(compute_budget)

    def predict_loss(self, compute_budget: float) -> float:
        return self.loss_fit.predict(compute_budget)

    def as_dict(self) -> dict[str, object]:
        return {
            "parameter_fit": self.parameter_fit.as_dict(),
            "dataset_fit": self.dataset_fit.as_dict(),
            "loss_fit": self.loss_fit.as_dict(),
            "optima": [optimum.as_dict() for optimum in self.optima],
        }


def dataset_tokens_for_compute(compute_budget: float, parameters: float) -> float:
    if compute_budget <= 0:
        raise ValueError("compute_budget must be positive")
    if parameters <= 0:
        raise ValueError("parameters must be positive")
    return compute_budget / (6.0 * parameters)


def load_isoflops_runs(path: str | Path) -> list[IsoFLOPsRun]:
    with Path(path).open() as f:
        payload = json.load(f)
    runs = [
        IsoFLOPsRun(
            parameters=int(record["parameters"]),
            compute_budget=float(record["compute_budget"]),
            final_loss=float(record["final_loss"]),
        )
        for record in payload
    ]
    if not runs:
        raise ValueError(f"no IsoFLOPs runs found in {path}")
    return runs


def select_isoflops_optima(runs: Iterable[IsoFLOPsRun]) -> tuple[IsoFLOPsOptimum, ...]:
    by_budget: dict[float, list[IsoFLOPsRun]] = defaultdict(list)
    for run in runs:
        by_budget[run.compute_budget].append(run)
    if not by_budget:
        raise ValueError("at least one run is required")

    optima = []
    for compute_budget, budget_runs in sorted(by_budget.items()):
        best_run = min(budget_runs, key=lambda run: run.final_loss)
        optima.append(IsoFLOPsOptimum.from_run(best_run))
    return tuple(optima)


def fit_isoflops_scaling_law(
    optima: Iterable[IsoFLOPsOptimum],
) -> IsoFLOPsScalingLaw:
    optima_tuple = tuple(optima)
    if len(optima_tuple) < 3:
        raise ValueError("at least three optima are required to fit all scaling laws")

    compute_budgets = [optimum.compute_budget for optimum in optima_tuple]
    parameter_fit = fit_power_law(
        compute_budgets,
        [float(optimum.parameters) for optimum in optima_tuple],
    )
    dataset_fit = fit_power_law(
        compute_budgets,
        [optimum.dataset_tokens for optimum in optima_tuple],
    )
    loss_fit = fit_loss_power_law(
        compute_budgets,
        [optimum.final_loss for optimum in optima_tuple],
    )
    return IsoFLOPsScalingLaw(
        parameter_fit=parameter_fit,
        dataset_fit=dataset_fit,
        loss_fit=loss_fit,
        optima=optima_tuple,
    )
