from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class PowerLawFit:
    """Fit for y = coefficient * x ** exponent."""

    coefficient: float
    exponent: float
    log_intercept: float
    rmse_log: float
    r_squared_log: float
    n_points: int

    def predict(self, x: float) -> float:
        if x <= 0:
            raise ValueError("x must be positive")
        return self.coefficient * x**self.exponent

    def as_dict(self) -> dict[str, float | int]:
        return {
            "coefficient": self.coefficient,
            "exponent": self.exponent,
            "log_intercept": self.log_intercept,
            "rmse_log": self.rmse_log,
            "r_squared_log": self.r_squared_log,
            "n_points": self.n_points,
        }


@dataclass(frozen=True)
class LossPowerLawFit:
    """Fit for loss = irreducible_loss + coefficient * compute ** exponent."""

    irreducible_loss: float
    coefficient: float
    exponent: float
    rmse: float
    rmse_log_excess: float
    r_squared: float
    n_points: int

    def predict(self, compute: float) -> float:
        if compute <= 0:
            raise ValueError("compute must be positive")
        return self.irreducible_loss + self.coefficient * compute**self.exponent

    def as_dict(self) -> dict[str, float | int]:
        return {
            "irreducible_loss": self.irreducible_loss,
            "coefficient": self.coefficient,
            "exponent": self.exponent,
            "rmse": self.rmse,
            "rmse_log_excess": self.rmse_log_excess,
            "r_squared": self.r_squared,
            "n_points": self.n_points,
        }


def fit_power_law(xs: Iterable[float], ys: Iterable[float]) -> PowerLawFit:
    x_values = list(xs)
    y_values = list(ys)
    if len(x_values) != len(y_values):
        raise ValueError("xs and ys must have the same length")
    if len(x_values) < 2:
        raise ValueError("at least two points are required to fit a power law")
    if any(x <= 0 for x in x_values) or any(y <= 0 for y in y_values):
        raise ValueError("power-law inputs must be positive")

    log_xs = [math.log(x) for x in x_values]
    log_ys = [math.log(y) for y in y_values]
    x_mean = _mean(log_xs)
    y_mean = _mean(log_ys)
    x_var = sum((x - x_mean) ** 2 for x in log_xs)
    if x_var == 0:
        raise ValueError("xs must not all be identical")

    exponent = sum((x - x_mean) * (y - y_mean) for x, y in zip(log_xs, log_ys)) / x_var
    log_intercept = y_mean - exponent * x_mean
    residuals = [y - (log_intercept + exponent * x) for x, y in zip(log_xs, log_ys)]
    ss_res = sum(residual**2 for residual in residuals)
    ss_tot = sum((y - y_mean) ** 2 for y in log_ys)
    r_squared = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return PowerLawFit(
        coefficient=math.exp(log_intercept),
        exponent=exponent,
        log_intercept=log_intercept,
        rmse_log=math.sqrt(ss_res / len(log_xs)),
        r_squared_log=r_squared,
        n_points=len(log_xs),
    )


def fit_loss_power_law(
    computes: Iterable[float],
    losses: Iterable[float],
    *,
    grid_size: int = 1000,
) -> LossPowerLawFit:
    """Fit loss = E + A * C ** b by scanning E and linearizing the excess loss.

    The assignment asks for a predicted final validation loss, but does not force a
    specific loss law. This lightweight fit is deliberately transparent: for each
    candidate E below the best observed loss, fit log(loss - E) against log(C),
    then choose the candidate with the lowest raw-loss SSE.
    """

    compute_values = list(computes)
    loss_values = list(losses)
    if len(compute_values) != len(loss_values):
        raise ValueError("computes and losses must have the same length")
    if len(compute_values) < 3:
        raise ValueError("at least three points are required to fit a loss law")
    if any(compute <= 0 for compute in compute_values):
        raise ValueError("compute values must be positive")
    if any(loss <= 0 for loss in loss_values):
        raise ValueError("losses must be positive")

    min_loss = min(loss_values)
    lower = max(1e-12, min_loss - max(5.0, min_loss * 0.9))
    upper = min_loss - max(1e-8, min_loss * 1e-6)
    if lower >= upper:
        lower = max(1e-12, min_loss * 0.01)

    best: LossPowerLawFit | None = None
    for index in range(grid_size):
        frac = index / max(1, grid_size - 1)
        irreducible_loss = lower + frac * (upper - lower)
        excess_losses = [loss - irreducible_loss for loss in loss_values]
        if any(excess <= 0 for excess in excess_losses):
            continue
        fit = fit_power_law(compute_values, excess_losses)
        predictions = [irreducible_loss + fit.predict(c) for c in compute_values]
        residuals = [loss - pred for loss, pred in zip(loss_values, predictions)]
        ss_res = sum(residual**2 for residual in residuals)
        loss_mean = _mean(loss_values)
        ss_tot = sum((loss - loss_mean) ** 2 for loss in loss_values)
        candidate = LossPowerLawFit(
            irreducible_loss=irreducible_loss,
            coefficient=fit.coefficient,
            exponent=fit.exponent,
            rmse=math.sqrt(ss_res / len(loss_values)),
            rmse_log_excess=fit.rmse_log,
            r_squared=1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot,
            n_points=len(loss_values),
        )
        if best is None or candidate.rmse < best.rmse:
            best = candidate

    if best is None:
        raise ValueError("could not fit a valid loss law")
    return best


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot compute mean of empty list")
    return sum(values) / len(values)
