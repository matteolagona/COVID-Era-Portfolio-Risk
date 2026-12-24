import numpy as np
import pandas as pd
import pytest

from var_engine.config import load_config, resolve_path
from var_engine.data import load_prices
from var_engine.models import normal_risk
from var_engine.paper_models import fit_student_t, fixed_hits, fixed_risk
from var_engine.portfolio import BuyAndHold, component_var


def test_same_amount_in_each_stock_at_the_start(prices):
    portfolio = BuyAndHold(prices, 1000)
    np.testing.assert_allclose(portfolio.positions.iloc[0], 1000)
    np.testing.assert_allclose(portfolio.opening_weights.iloc[0], 1 / 3)


def test_opening_weights_give_the_exact_loss(prices):
    portfolio = BuyAndHold(prices, 1000)
    linear = -(portfolio.asset_returns * portfolio.opening_weights).sum(axis=1)
    np.testing.assert_allclose(linear, portfolio.losses, atol=1e-14)
    np.testing.assert_allclose(portfolio.log_losses, -np.log(1 - portfolio.losses))


def test_component_var_sums_to_the_total(prices, covariance):
    exposures = BuyAndHold(prices, 1000).positions.iloc[-1]
    table = component_var(exposures, covariance, 0.99)
    sigma = np.sqrt(exposures @ covariance @ exposures)
    assert table["component_var"].sum() == pytest.approx(normal_risk(sigma, 0.99).var)
    assert table["share_of_var"].sum() == pytest.approx(1.0)
    assert table["standalone_var"].sum() > table["component_var"].sum()


def test_marginal_var_is_the_derivative(prices, covariance):
    exposures = BuyAndHold(prices, 1000).positions.iloc[-1]
    bumped = exposures + pd.Series({"A": 0.0, "B": 0.01, "C": 0.0})

    def total(x):
        return normal_risk(np.sqrt(x @ covariance @ x), 0.99).var

    slope = (total(bumped) - total(exposures)) / 0.01
    assert slope == pytest.approx(component_var(exposures, covariance, 0.99).loc["B", "marginal_var"], rel=1e-3)


def test_snapshot_must_be_sorted_and_complete(tmp_path, prices):
    path = tmp_path / "prices.csv"
    prices.rename_axis("date").to_csv(path)
    np.testing.assert_allclose(load_prices(path), prices)
    prices.iloc[::-1].rename_axis("date").to_csv(path)
    with pytest.raises(ValueError):
        load_prices(path)
    prices.replace(prices.iloc[5, 0], np.nan).rename_axis("date").to_csv(path)
    with pytest.raises(ValueError):
        load_prices(path)


def test_student_t_fit_recovers_the_parameters():
    sample = 0.001 + 0.01 * np.random.default_rng(2).standard_t(4, 50_000)
    nu, mu, sigma = fit_student_t(sample)
    assert (nu, mu, sigma) == (pytest.approx(4, abs=0.2), pytest.approx(0.001, abs=2e-4), pytest.approx(0.01, rel=0.02))


def test_the_paper_is_reproduced():
    config = load_config()
    portfolio = BuyAndHold(load_prices(resolve_path(config["data"]["snapshot"])), 1000)
    start, end = config["paper"]["in_sample"]
    risk = fixed_risk(portfolio.log_losses.loc[start:end], [0.95, 0.99])
    var = 100 * risk.xs("VaR", axis=1, level="measure")
    np.testing.assert_allclose(var.loc[0.95], [1.595, 1.927, 1.450], atol=2e-3)
    np.testing.assert_allclose(var.loc[0.99], [3.488, 2.756, 3.300], atol=2e-3)

    start, end = config["paper"]["out_of_sample"]
    losses = portfolio.log_losses.loc[start:end]
    assert fixed_hits(losses, risk, 0.95).sum().tolist() == [36, 22, 45]
    assert fixed_hits(losses, risk, 0.99).sum().tolist() == [2, 8, 3]
