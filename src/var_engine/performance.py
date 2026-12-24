from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from var_engine.models import empirical_risk, normal_risk

TRADING_DAYS = 252
BILL_DAYS = 91


def daily_risk_free(bill_rate: pd.Series) -> pd.Series:
    # The rate is a bank discount in %, known at the previous close and earned for each calendar day
    quarter = 1.0 / (1.0 - bill_rate / 100.0 * BILL_DAYS / 360.0)
    days = bill_rate.index.to_series().diff().dt.days
    return (quarter.shift(1) ** (days / BILL_DAYS) - 1.0).iloc[1:].rename("risk_free")


def growth(returns: pd.Series) -> np.ndarray:
    return np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy())])


def annual_return(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    return float(growth(returns)[-1] ** (trading_days / len(returns)) - 1.0)


def volatility(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    return float(returns.std(ddof=1) * np.sqrt(trading_days))


def sharpe_ratio(excess: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(trading_days))


def sortino_ratio(excess: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    # The downside deviation is an average over all the days, not only the negative ones
    downside = np.sqrt((np.minimum(excess, 0.0) ** 2).mean())
    return float(excess.mean() / downside * np.sqrt(trading_days))


def newey_west_lags(n: int) -> int:
    return int(4 * (n / 100) ** (2 / 9))


def long_run_covariance(moments: np.ndarray, n_lags: int) -> np.ndarray:
    n = len(moments)
    total = moments.T @ moments / n
    for lag in range(1, n_lags + 1):
        gamma = moments[lag:].T @ moments[:-lag] / n
        total += (1.0 - lag / (n_lags + 1)) * (gamma + gamma.T)
    return total


@dataclass(frozen=True)
class MarketModel:
    alpha: float
    beta: float
    alpha_se: float
    beta_se: float
    r_squared: float
    residual_volatility: float
    n: int

    def interval(self, name: str, confidence: float = 0.95) -> tuple[float, float]:
        width = norm.ppf(0.5 + confidence / 2) * getattr(self, f"{name}_se")
        return getattr(self, name) - width, getattr(self, name) + width

    @property
    def alpha_p_value(self) -> float:
        return float(2.0 * norm.sf(abs(self.alpha / self.alpha_se)))


def market_model(excess: pd.Series, market_excess: pd.Series, trading_days: int = TRADING_DAYS) -> MarketModel:
    y, x = excess.to_numpy(), market_excess.loc[excess.index].to_numpy()
    n = len(y)
    design = np.column_stack([np.ones(n), x])
    bread = np.linalg.inv(design.T @ design / n)
    coefficients = bread @ (design.T @ y / n)
    residuals = y - design @ coefficients
    covariance = bread @ long_run_covariance(design * residuals[:, None], newey_west_lags(n)) @ bread / n
    errors = np.sqrt(np.diag(covariance))
    return MarketModel(
        alpha=float(coefficients[0] * trading_days),
        beta=float(coefficients[1]),
        alpha_se=float(errors[0] * trading_days),
        beta_se=float(errors[1]),
        r_squared=float(1.0 - residuals.var() / y.var()),
        residual_volatility=float(np.sqrt(residuals @ residuals / (n - 2) * trading_days)),
        n=n,
    )


def alpha_contributions(
    asset_returns: pd.DataFrame, weights: pd.DataFrame, risk_free: pd.Series, market_excess: pd.Series,
    trading_days: int = TRADING_DAYS,
) -> pd.DataFrame:
    parts = weights * asset_returns.sub(risk_free, axis=0)
    x = market_excess - market_excess.mean()
    beta = parts.mul(x, axis=0).sum() / (x**2).sum()
    alpha = parts.mean() - beta * market_excess.mean()
    return pd.DataFrame({"alpha": alpha * trading_days, "beta": beta})


def sharpe_difference(a: pd.Series, b: pd.Series, trading_days: int = TRADING_DAYS) -> dict[str, float]:
    data = np.column_stack([a.to_numpy(), b.loc[a.index].to_numpy()])
    n = len(data)
    mean, second = data.mean(axis=0), (data**2).mean(axis=0)
    variance = second - mean**2
    ratios = mean / np.sqrt(variance)
    signs = np.array([1.0, -1.0])
    gradient = np.concatenate([signs * second / variance**1.5, -signs * 0.5 * mean / variance**1.5])
    moments = np.column_stack([data - mean, data**2 - second])
    error = np.sqrt(gradient @ long_run_covariance(moments, newey_west_lags(n)) @ gradient / n)
    difference = ratios[0] - ratios[1]
    return {
        "difference": float(difference * np.sqrt(trading_days)),
        "standard_error": float(error * np.sqrt(trading_days)),
        "p_value": float(2.0 * norm.sf(abs(difference / error))),
    }


def drawdowns(returns: pd.Series) -> pd.Series:
    path = growth(returns)
    return pd.Series((path / np.maximum.accumulate(path) - 1.0)[1:], index=returns.index, name="drawdown")


def drawdown_episodes(returns: pd.Series, start: pd.Timestamp, n_worst: int = 5) -> pd.DataFrame:
    path = growth(returns)
    dates = pd.DatetimeIndex([start]).append(returns.index)
    peaks = np.maximum.accumulate(path)
    at_peak = np.flatnonzero(path >= peaks)
    rows = []
    for i, peak in enumerate(at_peak):
        after = at_peak[i + 1] if i + 1 < len(at_peak) else len(path)
        if after == peak + 1:
            continue
        trough = peak + 1 + int(np.argmin(path[peak + 1:after]))
        recovered = after < len(path)
        rows.append(
            {
                "peak": dates[peak],
                "trough": dates[trough],
                "recovery": dates[after] if recovered else pd.NaT,
                "depth": path[trough] / path[peak] - 1.0,
                "days_to_trough": trough - peak,
                "days_to_recovery": after - trough if recovered else np.nan,
            }
        )
    columns = ["peak", "trough", "recovery", "depth", "days_to_trough", "days_to_recovery"]
    table = pd.DataFrame(rows, columns=columns).sort_values("depth", kind="stable")
    return table.head(n_worst).reset_index(drop=True).astype({"days_to_recovery": "Int64"})


def rebalanced_returns(prices: pd.DataFrame) -> pd.Series:
    returns = prices.pct_change().iloc[1:]
    months = returns.index.to_period("M")
    parts = []
    for _, block in returns.groupby(months):
        value = (1.0 + block).cumprod().mean(axis=1)
        parts.append(value / value.shift(1).fillna(1.0) - 1.0)
    return pd.concat(parts).rename("return")


def tail_risk(losses: pd.Series, level: float) -> dict[str, float]:
    data = losses.to_numpy()
    normal = normal_risk(np.sqrt((data**2).mean()), level)
    try:
        historical = empirical_risk(data, level)
        var, es = historical.var, historical.es
    except ValueError:
        var = es = np.nan
    return {"VaR historical": var, "ES historical": es, "VaR normal": normal.var, "ES normal": normal.es}


def performance_metrics(
    returns: pd.Series, risk_free: pd.Series, levels: list[float], min_days: int, trading_days: int = TRADING_DAYS
) -> dict[str, float]:
    excess = returns - risk_free.loc[returns.index]
    long_enough = len(returns) >= min_days
    metrics = {
        "Total return": float(growth(returns)[-1] - 1.0),
        "Annual return": annual_return(returns, trading_days) if long_enough else np.nan,
        "Volatility": volatility(returns, trading_days),
        "Sharpe": sharpe_ratio(excess, trading_days) if long_enough else np.nan,
        "Sortino": sortino_ratio(excess, trading_days) if long_enough else np.nan,
        "Maximum drawdown": float(min(drawdowns(returns).min(), 0.0)),
    }
    for level in levels:
        metrics |= {f"{name} {level:.0%}": value for name, value in tail_risk(-returns, level).items()}
    return metrics
