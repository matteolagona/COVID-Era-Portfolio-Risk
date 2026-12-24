from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


class BuyAndHold:
    def __init__(self, prices: pd.DataFrame, investment_per_stock: float):
        self.prices = prices
        self.shares = investment_per_stock / prices.iloc[0]
        self.positions = prices * self.shares
        self.value = self.positions.sum(axis=1).rename("value")

    @property
    def asset_returns(self) -> pd.DataFrame:
        return self.prices.pct_change().iloc[1:]

    @property
    def opening_weights(self) -> pd.DataFrame:
        # The weights of each day are the ones at the close of the day before
        return self.positions.div(self.value, axis=0).shift(1).iloc[1:]

    @property
    def loss_contributions(self) -> pd.DataFrame:
        return -self.asset_returns * self.opening_weights

    @property
    def losses(self) -> pd.Series:
        return -self.value.pct_change().iloc[1:].rename("loss")

    @property
    def log_losses(self) -> pd.Series:
        return -np.log(self.value).diff().iloc[1:].rename("loss")


def component_var(exposures: pd.Series, covariance: np.ndarray, level: float) -> pd.DataFrame:
    x = exposures.to_numpy(dtype=float)
    z = norm.ppf(level)
    sigma = np.sqrt(x @ covariance @ x)
    marginal = z * (covariance @ x) / sigma
    component = x * marginal
    standalone = z * np.abs(x) * np.sqrt(np.diag(covariance))
    return pd.DataFrame(
        {
            "weight": x / x.sum(),
            "standalone_var": standalone,
            "marginal_var": marginal,
            "component_var": component,
            "share_of_var": component / component.sum(),
        },
        index=exposures.index,
    )


def component_es(contributions: pd.DataFrame, level: float) -> pd.Series:
    losses = contributions.sum(axis=1).to_numpy()
    tail = len(losses) * (1.0 - level)
    n_above = int(np.floor(round(tail, 9)))
    if n_above < 1:
        raise ValueError(f"{len(losses)} observations are not enough for a level of {level}.")
    # Same weights as in empirical_risk, so the sum is exactly the historical ES
    worst = np.argsort(-losses, kind="stable")[: n_above + 1]
    weights = np.ones(len(worst))
    weights[-1] = tail - n_above
    return (contributions.iloc[worst].mul(weights, axis=0).sum() / tail).rename("component_es")
