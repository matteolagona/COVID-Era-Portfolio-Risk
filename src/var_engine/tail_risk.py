from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import digamma
from scipy.stats import t

from var_engine.models import DOF_BOUNDS, RiskEstimate, empirical_risk, normal_risk

PARAMETRIC_T = "Parametric (Student-t)"
BASEL_ES_LEVEL = 0.975
BASEL_VAR_LEVEL = 0.99


def standard_t_risk(dof, level: float) -> tuple:
    q = t.ppf(level, dof)
    return q, t.pdf(q, dof) / (1.0 - level) * (dof + q**2) / (dof - 1.0)


def unit_scale(dof):
    return np.sqrt((dof - 2.0) / dof)


def unit_risk(level: float, dof: float | None = None) -> RiskEstimate:
    if dof is None:
        return normal_risk(1.0, level)
    var, es = standard_t_risk(dof, level)
    return RiskEstimate(float(unit_scale(dof) * var), float(unit_scale(dof) * es))


def crossing_level(dof: float, measure: str) -> float:
    def gap(level):
        return getattr(unit_risk(level, dof), measure) - getattr(unit_risk(level), measure)

    return float(brentq(gap, 0.6, 1.0 - 1e-6))


def equivalent_es_level(var_level: float, dof: float | None = None) -> float:
    target = unit_risk(var_level, dof).var
    return float(brentq(lambda level: unit_risk(level, dof).es - target, 0.5, var_level))


def ratio_table(levels: list[float], dofs: list[float]) -> pd.DataFrame:
    rows = {}
    for dof in [None, *dofs]:
        risks = {level: unit_risk(level, dof) for level in levels}
        rows[distribution_name(dof)] = {
            **{f"{100 * level:g}%": risk.es / risk.var for level, risk in risks.items()},
            "limit": 1.0 if dof is None else dof / (dof - 1.0),
        }
    return pd.DataFrame(rows).T.rename_axis("distribution")


def equivalence_table(dofs: list[float]) -> pd.DataFrame:
    rows = {}
    for dof in [None, *dofs]:
        var, es = unit_risk(BASEL_VAR_LEVEL, dof).var, unit_risk(BASEL_ES_LEVEL, dof).es
        rows[distribution_name(dof)] = {
            "var_99": var, "es_975": es, "ratio": es / var, "es_level": equivalent_es_level(BASEL_VAR_LEVEL, dof),
            "same_var_level": np.nan if dof is None else crossing_level(dof, "var"),
            "same_es_level": np.nan if dof is None else crossing_level(dof, "es"),
        }
    return pd.DataFrame(rows).T.rename_axis("distribution")


def distribution_name(dof: float | None) -> str:
    return "Normal" if dof is None else f"Student-t, {dof:g} df"


def discrete_risk(losses: list[float], probabilities: list[float], level: float) -> RiskEstimate:
    values, weights = np.array(losses, dtype=float), np.array(probabilities, dtype=float)
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    var = values[np.searchsorted(np.cumsum(weights).round(12), level)]
    above = values > var
    tail = 1.0 - level
    es = (values[above] @ weights[above] + var * (tail - weights[above].sum())) / tail
    return RiskEstimate(float(var), float(es))


def two_loans(default_probability: float, loss: float, level: float) -> pd.DataFrame:
    p = default_probability
    single = discrete_risk([0.0, loss], [1.0 - p, p], level)
    both = discrete_risk([0.0, loss, 2.0 * loss], [(1.0 - p) ** 2, 2.0 * p * (1.0 - p), p**2], level)
    rows = {
        "One loan": (single.var, single.es),
        "Sum of the two loans": (2.0 * single.var, 2.0 * single.es),
        "Portfolio of the two loans": (both.var, both.es),
    }
    return pd.DataFrame(rows, index=["VaR", "ES"]).T


def rolling_windows(values: np.ndarray, window: int) -> np.ndarray:
    # The last window is dropped, it has no following day to forecast
    return np.lib.stride_tricks.sliding_window_view(values, window, axis=0)[:-1]


def current_weight_losses(asset_returns: pd.DataFrame, opening_weights: pd.DataFrame, window: int) -> pd.DataFrame:
    days = asset_returns.index[window:]
    history = rolling_windows(asset_returns.to_numpy(), window)
    weights = opening_weights.loc[days, asset_returns.columns].to_numpy()
    return pd.DataFrame(-np.einsum("dsw,ds->dw", history, weights), index=days)


def row_risk(samples: np.ndarray, level: float) -> np.ndarray:
    risks = [empirical_risk(row, level) for row in samples]
    return np.array([(risk.var, risk.es) for risk in risks]).T


def subadditivity_ratios(
    asset_returns: pd.DataFrame, opening_weights: pd.DataFrame, window: int, level: float
) -> pd.DataFrame:
    names, days = asset_returns.columns, asset_returns.index[window:]
    history = -rolling_windows(asset_returns.to_numpy(), window)
    weights = opening_weights.loc[days, names].to_numpy()
    alone = np.stack([row_risk(history[:, i], level) for i in range(len(names))], axis=2)

    total = row_risk(current_weight_losses(asset_returns, opening_weights, window).to_numpy(), level)
    ratios = {"Portfolio": total / (alone * weights).sum(axis=2)}
    for i, j in combinations(range(len(names)), 2):
        pair = row_risk(history[:, i] + history[:, j], level)
        ratios[f"{names[i]}-{names[j]}"] = pair / (alone[:, :, i] + alone[:, :, j])
    return pd.concat({name: pd.DataFrame(r.T, days, ["VaR", "ES"]) for name, r in ratios.items()}, axis=1)


def _fit_log_scale(squares: np.ndarray, dof: np.ndarray, log_scale: np.ndarray) -> np.ndarray:
    for _ in range(50):
        ratio = squares * np.exp(-2.0 * log_scale)[:, None]
        share = ratio / (dof[:, None] + ratio)
        score = (dof + 1.0) * share.mean(axis=1) - 1.0
        step = score / (2.0 * (dof + 1.0) * (share * (1.0 - share)).mean(axis=1))
        log_scale = log_scale + np.clip(step, -1.0, 1.0)
        if np.abs(step).max() < 1e-9:
            break
    return log_scale


def fit_centred_t(samples: np.ndarray, bounds: tuple[float, float] = DOF_BOUNDS) -> tuple[np.ndarray, np.ndarray]:
    squares = np.asarray(samples, dtype=float) ** 2
    low, high = np.full(len(squares), 1.0 / bounds[1]), np.full(len(squares), 1.0 / bounds[0])
    log_scale = 0.5 * np.log(squares.mean(axis=1))
    for _ in range(30):
        inverse = 0.5 * (low + high)
        dof = 1.0 / inverse
        log_scale = _fit_log_scale(squares, dof, log_scale)
        ratio = squares * np.exp(-2.0 * log_scale)[:, None]
        # A positive score means that the likelihood increases with the degrees of freedom
        score = digamma((dof + 1.0) / 2.0) - digamma(dof / 2.0) - np.log1p(ratio / dof[:, None]).mean(axis=1)
        low, high = np.where(score > 0, low, inverse), np.where(score > 0, inverse, high)
    return dof, np.exp(log_scale)


def rolling_t_parameters(window_losses: pd.DataFrame, bounds: tuple[float, float] = DOF_BOUNDS) -> pd.DataFrame:
    dof, scale = fit_centred_t(window_losses.to_numpy(), bounds)
    return pd.DataFrame({"dof": dof, "scale": scale}, index=window_losses.index)


def student_t_forecasts(parameters: pd.DataFrame, levels: list[float]) -> pd.DataFrame:
    columns = {}
    for level in levels:
        var, es = standard_t_risk(parameters["dof"].to_numpy(), level)
        columns[(PARAMETRIC_T, "VaR", level)] = parameters["scale"] * var
        columns[(PARAMETRIC_T, "ES", level)] = parameters["scale"] * es
    return pd.DataFrame(columns).rename_axis(columns=["model", "measure", "level"])
