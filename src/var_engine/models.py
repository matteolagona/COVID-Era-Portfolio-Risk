from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import norm, t

DOF_BOUNDS = (2.1, 100.0)


@dataclass(frozen=True)
class RiskEstimate:
    var: float
    es: float


def empirical_risk(losses: np.ndarray, level: float) -> RiskEstimate:
    losses = np.asarray(losses, dtype=float)
    n = losses.size
    tail = n * (1.0 - level)
    # Rounding avoids that 500 * 0.01 becomes 5.000000000000004
    n_above = int(np.floor(round(tail, 9)))
    if n_above < 1:
        raise ValueError(f"{n} observations are not enough for a level of {level}.")
    k = n - n_above - 1
    ordered = np.partition(losses, k)
    above = ordered[k + 1:]
    es = (above.sum() + (tail - n_above) * ordered[k]) / tail
    return RiskEstimate(float(ordered[k]), float(es))


def normal_risk(sigma: float, level: float) -> RiskEstimate:
    z = norm.ppf(level)
    return RiskEstimate(float(sigma * z), float(sigma * norm.pdf(z) / (1.0 - level)))


def equal_weight_covariance(returns: np.ndarray) -> np.ndarray:
    return returns.T @ returns / len(returns)


def ewma_covariance(returns: np.ndarray, decay: float) -> np.ndarray:
    weights = decay ** np.arange(len(returns) - 1, -1, -1)
    weights /= weights.sum()
    return (returns * weights[:, None]).T @ returns


def student_t_loglik(dof: float, returns: np.ndarray, covariance: np.ndarray) -> float:
    n, d = returns.shape
    chol = np.linalg.cholesky(covariance * (dof - 2.0) / dof)
    distances = (np.linalg.solve(chol, returns.T) ** 2).sum(axis=0)
    log_det = 2.0 * np.log(np.diag(chol)).sum()
    constant = gammaln((dof + d) / 2.0) - gammaln(dof / 2.0) - 0.5 * (d * np.log(dof * np.pi) + log_det)
    return float(n * constant - 0.5 * (dof + d) * np.log1p(distances / dof).sum())


def fit_dof(returns: np.ndarray) -> float:
    covariance = equal_weight_covariance(returns)
    result = minimize_scalar(
        lambda x: -student_t_loglik(1.0 / x, returns, covariance),
        bounds=(1.0 / DOF_BOUNDS[1], 1.0 / DOF_BOUNDS[0]),
        method="bounded",
    )
    return float(1.0 / result.x)


def rolling_dof(returns: pd.DataFrame, window: int, refit_days: int) -> pd.Series:
    data = returns.to_numpy()
    days = range(window, len(data), refit_days)
    return pd.Series([fit_dof(data[t - window:t]) for t in days], index=returns.index[list(days)], name="dof")


class CopulaMargins:
    def __init__(self, dof: float):
        self.scale = np.sqrt((dof - 2.0) / dof)
        self.grid = np.linspace(-8.0, 8.0, 4001)
        self.values = self.scale * t.ppf(norm.cdf(self.grid), dof)
        self.values[self.grid > 0] = -self.values[self.grid < 0][::-1]
        self._correlations = self._correlation_map()

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return np.interp(z, self.grid, self.values)

    def _correlation_map(self) -> tuple[np.ndarray, np.ndarray]:
        step = self.grid[1] - self.grid[0]
        density = norm.pdf(self.grid) * step
        previous, current = np.zeros_like(self.grid), np.ones_like(self.grid)
        rho = np.linspace(-1.0, 1.0, 401)
        output = np.zeros_like(rho)
        for k in range(1, 40):
            previous, current = current, (self.grid * current - np.sqrt(k - 1) * previous) / np.sqrt(k)
            output += (density @ (self.values * current)) ** 2 * rho**k
        return rho, output / output[-1]

    def gaussian_correlation(self, target: np.ndarray) -> np.ndarray:
        # The transformation of the margins lowers the correlation, which is corrected here
        rho, output = self._correlations
        adjusted = np.interp(target, output, rho)
        np.fill_diagonal(adjusted, 1.0)
        return adjusted


class VarianceCovariance:
    def __init__(self, decay: float | None = None):
        self.decay = decay
        self.name = "Variance-Covariance" if decay is None else "Variance-Covariance (EWMA)"

    def estimate(self, returns, weights, levels, rng=None):
        covariance = (
            equal_weight_covariance(returns) if self.decay is None else ewma_covariance(returns, self.decay)
        )
        sigma = np.sqrt(weights @ covariance @ weights)
        return {level: normal_risk(sigma, level) for level in levels}


def simulation_error(
    returns: np.ndarray, weights: np.ndarray, levels: list[float], draws: list[int], n_runs: int = 50
) -> pd.DataFrame:
    exact = VarianceCovariance().estimate(returns, weights, levels)
    rows = {}
    for n in draws:
        model = MonteCarlo("normal", n)
        runs = [model.estimate(returns, weights, levels, np.random.default_rng([n, i])) for i in range(n_runs)]
        rows[n] = {q: np.sqrt(np.mean([(run[q].var / exact[q].var - 1) ** 2 for run in runs])) for q in levels}
    return pd.DataFrame(rows).T.rename_axis(index="draws", columns="level")


class IndependentStocks:
    name = "Independent stocks (normal)"

    def estimate(self, returns, weights, levels, rng=None):
        variances = (returns**2).mean(axis=0)
        sigma = np.sqrt(weights**2 @ variances)
        return {level: normal_risk(sigma, level) for level in levels}


class HistoricalSimulation:
    name = "Historical Simulation"

    def estimate(self, returns, weights, levels, rng=None):
        losses = -returns @ weights
        return {level: empirical_risk(losses, level) for level in levels}


class MonteCarlo:
    NAMES = {
        "normal": "Monte Carlo (normal)",
        "student-t": "Monte Carlo (Student-t)",
        "gauss-copula": "Monte Carlo (Gauss copula, t margins)",
    }

    def __init__(self, distribution: str = "normal", n_simulations: int = 10_000):
        self.name = self.NAMES[distribution]
        self.distribution = distribution
        self.n_simulations = n_simulations
        self.dof: float | None = None

    def fit(self, returns: np.ndarray) -> None:
        if self.distribution != "normal":
            self.dof = fit_dof(returns)
        if self.distribution == "gauss-copula":
            self.margins = CopulaMargins(self.dof)

    def simulate(self, covariance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        normals = rng.standard_normal((self.n_simulations, len(covariance)))
        if self.distribution == "gauss-copula":
            vols = np.sqrt(np.diag(covariance))
            correlation = self.margins.gaussian_correlation(covariance / np.outer(vols, vols))
            return self.margins(normals @ np.linalg.cholesky(correlation).T) * vols
        shocks = normals @ np.linalg.cholesky(covariance).T
        if self.distribution == "normal":
            return shocks
        mixing = rng.chisquare(self.dof, self.n_simulations)
        return shocks * np.sqrt((self.dof - 2.0) / mixing)[:, None]

    def estimate(self, returns, weights, levels, rng=None):
        if self.dof is None:
            self.fit(returns)
        losses = -self.simulate(equal_weight_covariance(returns), rng) @ weights
        return {level: empirical_risk(losses, level) for level in levels}


def build_models(risk: dict) -> list:
    return [
        VarianceCovariance(),
        VarianceCovariance(risk["ewma_lambda"]),
        HistoricalSimulation(),
        MonteCarlo("normal", risk["n_simulations"]),
        MonteCarlo("student-t", risk["n_simulations"]),
        IndependentStocks(),
        MonteCarlo("gauss-copula", risk["n_simulations"]),
    ]
