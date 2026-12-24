from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from var_engine.coverage import TestResult


def rolling_forecasts(
    asset_returns: pd.DataFrame, opening_weights: pd.DataFrame, models: list, levels: list[float],
    window: int, seed: int, refit_days: int = 21,
) -> pd.DataFrame:
    returns = asset_returns.to_numpy()
    weights = opening_weights[asset_returns.columns].reindex(asset_returns.index).to_numpy()
    if len(returns) <= window:
        raise ValueError("The sample must be longer than the estimation window.")

    rows = []
    for step, t in enumerate(range(window, len(returns))):
        history = returns[t - window:t]
        row = {}
        for number, model in enumerate(models):
            if step % refit_days == 0 and hasattr(model, "fit"):
                model.fit(history)
            rng = np.random.default_rng([seed, number, t])
            for level, risk in model.estimate(history, weights[t], levels, rng).items():
                row[(model.name, "VaR", level)] = risk.var
                row[(model.name, "ES", level)] = risk.es
        rows.append(row)

    forecasts = pd.DataFrame(rows, index=asset_returns.index[window:])
    forecasts.columns = pd.MultiIndex.from_tuples(forecasts.columns, names=["model", "measure", "level"])
    return forecasts


def var_forecasts(forecasts: pd.DataFrame, level: float) -> pd.DataFrame:
    return forecasts.xs(("VaR", level), axis=1, level=("measure", "level"))


def violations(losses: pd.Series, forecasts: pd.DataFrame, level: float) -> pd.DataFrame:
    var = var_forecasts(forecasts, level)
    return var.lt(losses.reindex(var.index), axis=0)


def quantile_loss(losses: pd.Series, var: pd.DataFrame, level: float) -> pd.DataFrame:
    excess = var.rsub(losses.reindex(var.index), axis=0)
    return excess * (level - (excess < 0))


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, n_lags: int | None = None) -> TestResult:
    difference = (loss_a - loss_b).to_numpy()
    n = len(difference)
    n_lags = int(4 * (n / 100) ** (2 / 9)) if n_lags is None else n_lags
    centred = difference - difference.mean()
    variance = centred @ centred / n
    for lag in range(1, n_lags + 1):
        variance += 2.0 * (1.0 - lag / (n_lags + 1)) * (centred[lag:] @ centred[:-lag]) / n
    statistic = difference.mean() / np.sqrt(variance / n)
    return TestResult(float(statistic), float(2.0 * norm.sf(abs(statistic))))
