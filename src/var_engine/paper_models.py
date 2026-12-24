from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


def fit_student_t(losses: np.ndarray) -> tuple[float, float, float]:
    def nll(params):
        mu, log_sigma, log_nu = params
        return -stats.t.logpdf(losses, np.exp(log_nu) + 2.01, mu, np.exp(log_sigma)).sum()

    start = [np.mean(losses), np.log(np.std(losses, ddof=1)), np.log(6 - 2.01)]
    mu, log_sigma, log_nu = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000}).x
    return float(np.exp(log_nu) + 2.01), float(mu), float(np.exp(log_sigma))


def fixed_risk(losses: np.ndarray, levels: list[float]) -> pd.DataFrame:
    losses = np.asarray(losses, dtype=float)
    mu, sigma = losses.mean(), losses.std(ddof=1)
    nu, t_mu, t_sigma = fit_student_t(losses)
    rows = {}
    for level in levels:
        empirical = np.quantile(losses, level)
        z, q = stats.norm.ppf(level), stats.t.ppf(level, nu)
        t_tail = stats.t.pdf(q, nu) / (1 - level) * (nu + q**2) / (nu - 1)
        rows[level] = {
            ("Empirical", "VaR"): empirical,
            ("Empirical", "ES"): losses[losses >= empirical].mean(),
            ("Normal", "VaR"): mu + sigma * z,
            ("Normal", "ES"): mu + sigma * stats.norm.pdf(z) / (1 - level),
            ("Student-t", "VaR"): t_mu + t_sigma * q,
            ("Student-t", "ES"): t_mu + t_sigma * t_tail,
        }
    table = pd.DataFrame(rows).T
    table.index.name, table.columns.names = "level", ["model", "measure"]
    return table


def fixed_hits(losses: pd.Series, risk: pd.DataFrame, level: float) -> pd.DataFrame:
    var = risk.xs("VaR", axis=1, level="measure").loc[level]
    return pd.DataFrame({model: losses >= threshold for model, threshold in var.items()})
