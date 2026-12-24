import numpy as np
import pandas as pd
import pytest

from var_engine.models import empirical_risk, equal_weight_covariance, normal_risk
from var_engine.performance import (
    alpha_contributions, annual_return, daily_risk_free, drawdown_episodes, drawdowns, market_model,
    newey_west_lags, performance_metrics, rebalanced_returns, sharpe_difference, sharpe_ratio, sortino_ratio,
    tail_risk,
)
from var_engine.portfolio import BuyAndHold, component_es, component_var

LEVELS = [0.95, 0.99]


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


@pytest.fixture
def market(prices):
    noise = np.random.default_rng(8).normal(0.0002, 0.006, len(prices) - 1)
    return prices.pct_change().iloc[1:].mean(axis=1) + noise


@pytest.fixture
def risk_free(market):
    return pd.Series(np.linspace(0.0, 0.0002, len(market)), index=market.index)


def test_risk_free_uses_the_previous_rate_and_the_calendar_days():
    dates = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08"])
    rate = daily_risk_free(pd.Series([5.0, 4.0, 9.0], index=dates))
    quarter = [1 / (1 - 0.05 * 91 / 360), 1 / (1 - 0.04 * 91 / 360)]
    np.testing.assert_allclose(rate, [quarter[0] ** (1 / 91) - 1, quarter[1] ** (3 / 91) - 1])


def test_ratios_by_hand():
    excess = series([0.02, -0.01, 0.03, -0.02])
    assert sharpe_ratio(excess) == pytest.approx(0.005 / np.sqrt(0.0017 / 3) * np.sqrt(252))
    assert sortino_ratio(excess) == pytest.approx(0.005 / np.sqrt(0.0005 / 4) * np.sqrt(252))


def test_annual_return_is_geometric():
    assert annual_return(series([0.1, -0.1] * 126)) == pytest.approx(0.99**126 - 1)
    assert annual_return(series([0.001] * 504)) == pytest.approx(1.001**252 - 1)


def test_market_model_matches_statsmodels(prices, market, risk_free):
    sm = pytest.importorskip("statsmodels.api")
    y, x = -BuyAndHold(prices, 1000).losses - risk_free, market - risk_free
    model = market_model(y, x)
    lags = newey_west_lags(len(y))
    fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    np.testing.assert_allclose([model.alpha / 252, model.beta], fit.params, rtol=1e-8)
    np.testing.assert_allclose([model.alpha_se / 252, model.beta_se], fit.bse, rtol=1e-8)
    np.testing.assert_allclose(np.array(model.interval("alpha")) / 252, fit.conf_int().iloc[0], rtol=1e-8)
    assert model.alpha_p_value == pytest.approx(fit.pvalues.iloc[0])
    assert model.r_squared == pytest.approx(fit.rsquared)
    assert model.residual_volatility == pytest.approx(np.sqrt(fit.mse_resid * 252))


def test_alpha_and_beta_are_recovered():
    rng = np.random.default_rng(4)
    x = series(rng.normal(0.0004, 0.01, 60_000), "1700-01-01")
    model = market_model(0.0002 + 0.8 * x + rng.normal(0, 0.002, len(x)), x)
    assert model.beta == pytest.approx(0.8, abs=0.005)
    assert abs(model.alpha - 0.0504) < 4 * model.alpha_se


def test_alpha_contributions_sum_to_the_portfolio(prices, market, risk_free):
    portfolio = BuyAndHold(prices, 1000)
    table = alpha_contributions(portfolio.asset_returns, portfolio.opening_weights, risk_free, market - risk_free)
    model = market_model(-portfolio.losses - risk_free, market - risk_free)
    np.testing.assert_allclose(table.sum(), [model.alpha, model.beta])


def test_sharpe_difference(market, risk_free, prices):
    a, b = -BuyAndHold(prices, 1000).losses - risk_free, market - risk_free
    test, reverse = sharpe_difference(a, b), sharpe_difference(b, a)
    assert test["difference"] == pytest.approx(sharpe_ratio(a) - sharpe_ratio(b), rel=0.01)
    assert reverse["difference"] == pytest.approx(-test["difference"])
    assert reverse["p_value"] == pytest.approx(test["p_value"])


def test_sharpe_difference_has_the_size_of_the_simulation():
    rng = np.random.default_rng(3)
    draws = rng.multivariate_normal([0.0005, 0.0005], 1e-4 * np.array([[1, 0.6], [0.6, 1]]), size=(250, 500))
    tests = [sharpe_difference(series(d[:, 0]), series(d[:, 1])) for d in draws]
    spread = np.std([t["difference"] for t in tests])
    assert np.mean([t["standard_error"] for t in tests]) == pytest.approx(spread, rel=0.15)


def test_drawdowns_by_hand():
    # Path: 1, 1.1, 0.88, 1.1, 1.21, 1.089
    returns = series([0.1, -0.2, 0.25, 0.1, -0.1])
    np.testing.assert_allclose(drawdowns(returns), [0, -0.2, 0, 0, -0.1], atol=1e-12)
    table = drawdown_episodes(returns, pd.Timestamp("2019-12-31"))
    np.testing.assert_allclose(table["depth"], [-0.2, -0.1])
    first, last = table.iloc[0], table.iloc[1]
    assert (first["peak"], first["trough"], first["recovery"]) == tuple(returns.index[[0, 1, 2]])
    assert (first["days_to_trough"], first["days_to_recovery"]) == (1, 1)
    assert pd.isna(last["recovery"]) and pd.isna(last["days_to_recovery"])


def test_a_loss_on_the_first_day_is_a_drawdown():
    returns = series([-0.1, 0.05])
    assert drawdowns(returns).iloc[0] == pytest.approx(-0.1)
    assert drawdown_episodes(returns, pd.Timestamp("2019-12-31"))["peak"].iloc[0] == pd.Timestamp("2019-12-31")
    assert drawdown_episodes(series([0.1, 0.1]), pd.Timestamp("2019-12-31")).empty


def test_deepest_episode_is_the_maximum_drawdown(prices):
    returns = -BuyAndHold(prices, 1000).losses
    table = drawdown_episodes(returns, prices.index[0], 3)
    assert table["depth"].iloc[0] == pytest.approx(drawdowns(returns).min())
    assert table["depth"].is_monotonic_increasing


def test_rebalancing_goes_back_to_equal_weights_every_month(prices):
    returns = rebalanced_returns(prices)
    single = prices.pct_change().iloc[1:]
    first = ~returns.index.to_period("M").duplicated()
    np.testing.assert_allclose(returns[first], single[first].mean(axis=1))
    month = returns.index.to_period("M") == pd.Period("2020-03")
    expected = (1 + single[month]).prod().mean()
    assert (1 + returns[month]).prod() == pytest.approx(expected)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("n_days", [400, 250, 130])
def test_component_es_sums_to_the_historical_es(prices, level, n_days):
    contributions = BuyAndHold(prices, 1000).loss_contributions.tail(n_days)
    total = empirical_risk(contributions.sum(axis=1).to_numpy(), level).es
    assert component_es(contributions, level).sum() == pytest.approx(total)


def test_component_es_by_hand():
    contributions = pd.DataFrame({"A": [5.0, 0.0, 1.0, 0.0], "B": [-1.0, 3.0, 1.0, 0.0]})
    # The losses are 4, 3, 2 and 0, and half of the third one is in the tail
    result = component_es(contributions, 1 - 2.5 / 4)
    np.testing.assert_allclose(result, [5.5 / 2.5, 2.5 / 2.5])


def test_component_es_is_the_derivative(prices):
    returns = prices.pct_change().iloc[1:]
    exposures = pd.Series({"A": 500.0, "B": 300.0, "C": 200.0})
    slope = (
        empirical_risk(-(returns @ (exposures * [1.0001, 1, 1])), 0.95).es - empirical_risk(-(returns @ exposures), 0.95).es
    ) / 0.0001
    assert component_es(-returns * exposures, 0.95)["A"] == pytest.approx(slope, rel=1e-6)


def test_component_var_of_the_loss_contributions(prices):
    portfolio = BuyAndHold(prices, 1000)
    contributions = portfolio.loss_contributions
    table = component_var(pd.Series(1.0, contributions.columns), equal_weight_covariance(contributions.to_numpy()), 0.99)
    sigma = np.sqrt((portfolio.losses**2).mean())
    assert table["component_var"].sum() == pytest.approx(normal_risk(sigma, 0.99).var)


def test_risk_is_missing_when_the_period_is_too_short(prices):
    losses = BuyAndHold(prices, 1000).losses
    assert np.isnan(tail_risk(losses.head(99), 0.99)["ES historical"])
    assert tail_risk(losses.head(99), 0.99)["ES normal"] > 0
    assert tail_risk(losses.head(100), 0.99)["VaR historical"] == pytest.approx(losses.head(100).nlargest(2).iloc[1])
    with pytest.raises(ValueError):
        component_es(BuyAndHold(prices, 1000).loss_contributions.head(99), 0.99)


def test_short_periods_are_not_annualised(prices, risk_free):
    returns = -BuyAndHold(prices, 1000).losses
    short = performance_metrics(returns.head(119), risk_free, LEVELS, 120)
    long = performance_metrics(returns.head(120), risk_free, LEVELS, 120)
    names = ["Annual return", "Sharpe", "Sortino"]
    assert np.isnan([short[n] for n in names]).all() and np.isfinite([long[n] for n in names]).all()
    assert short["Total return"] == pytest.approx(prices.iloc[119].div(prices.iloc[0]).mean() - 1)
