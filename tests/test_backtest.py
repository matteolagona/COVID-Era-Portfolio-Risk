import numpy as np
import pandas as pd
import pytest

from var_engine.backtest import diebold_mariano, quantile_loss, rolling_forecasts, violations
from var_engine.coverage import conditional_coverage_test, independence_test, kupiec_test
from var_engine.models import HistoricalSimulation, MonteCarlo, VarianceCovariance
from var_engine.portfolio import BuyAndHold
from var_engine.traffic_light import (
    block_counts, capital_multiplier, rolling_zones, traffic_light_zone, zone_shares, zone_table,
)

WINDOW = 250


def forecast(prices):
    portfolio = BuyAndHold(prices, 1000)
    models = [VarianceCovariance(), VarianceCovariance(0.94), HistoricalSimulation(), MonteCarlo("student-t", 1000)]
    return rolling_forecasts(portfolio.asset_returns, portfolio.opening_weights, models, [0.95, 0.99], WINDOW, seed=1)


def test_forecasts_do_not_use_the_future(prices):
    base = forecast(prices)
    changed = prices.copy()
    changed.iloc[320:] *= np.array([0.5, 1.5, 0.2])
    shocked = forecast(changed)
    until = prices.index[320]
    pd.testing.assert_frame_equal(base.loc[:until], shocked.loc[:until])
    assert (shocked.loc[prices.index[321]] != base.loc[prices.index[321]]).any()


def test_forecast_uses_the_previous_window_and_weights(prices):
    returns = prices.pct_change().iloc[1:]
    day = returns.index[WINDOW + 10]
    positions = 1000 * prices.loc[prices.index[WINDOW + 10]] / prices.iloc[0]
    history = returns.iloc[10:10 + WINDOW].to_numpy()
    expected = VarianceCovariance().estimate(history, (positions / positions.sum()).to_numpy(), [0.99])[0.99].var
    assert forecast(prices).loc[day, ("Variance-Covariance", "VaR", 0.99)] == pytest.approx(expected)


def test_violations_are_strict_exceedances():
    index = pd.bdate_range("2020-01-01", periods=3)
    columns = pd.MultiIndex.from_tuples([("M", "VaR", 0.99)], names=["model", "measure", "level"])
    hits = violations(pd.Series([0.5, 1.0, 1.5], index=index), pd.DataFrame([1.0] * 3, index, columns), 0.99)
    assert hits["M"].tolist() == [False, False, True]


def test_kupiec_by_hand_and_limits():
    by_hand = 2 * (8 * np.log(8 / 501) + 493 * np.log(493 / 501) - 8 * np.log(0.01) - 493 * np.log(0.99))
    assert kupiec_test(8, 501, 0.99).statistic == pytest.approx(by_hand)
    assert kupiec_test(5, 500, 0.99).statistic == pytest.approx(0.0, abs=1e-10)
    assert kupiec_test(0, 250, 0.99).statistic == pytest.approx(-500 * np.log(0.99))


def test_kupiec_critical_region_for_250_days():
    accepted = [x for x in range(20) if kupiec_test(x, 250, 0.99).p_value > 0.05]
    assert accepted == [1, 2, 3, 4, 5, 6]


def test_kupiec_matches_the_paper():
    assert kupiec_test(36, 501, 0.95).statistic == pytest.approx(4.464, abs=1e-3)
    assert kupiec_test(8, 501, 0.99).p_value == pytest.approx(0.217, abs=1e-3)


def test_independence_by_hand():
    # Transitions: n00 = 4, n01 = 2, n10 = 1, n11 = 2
    pooled = 4 * np.log(4 / 9) + 5 * np.log(5 / 9)
    separate = 2 * np.log(2 / 6) + 4 * np.log(4 / 6) + 2 * np.log(2 / 3) + np.log(1 / 3)
    statistic = independence_test([0, 0, 0, 1, 1, 1, 0, 0, 0, 1]).statistic
    assert statistic == pytest.approx(2 * (separate - pooled))


def test_clusters_are_detected():
    clustered = np.zeros(1000, dtype=int)
    clustered[500:510] = 1
    spread = np.zeros(1000, dtype=int)
    spread[50::100] = 1
    assert independence_test(clustered).p_value < 0.001
    assert independence_test(spread).p_value > 0.05
    assert kupiec_test(10, 1000, 0.99).p_value > 0.99
    assert conditional_coverage_test(clustered, 0.99).p_value < 0.001


def test_traffic_light_boundaries():
    assert [traffic_light_zone(x) for x in range(13)] == ["Green"] * 5 + ["Yellow"] * 5 + ["Red"] * 3


def test_basel_probabilities_and_multipliers():
    probabilities = zone_table()["cumulative_probability"]
    np.testing.assert_allclose(probabilities.loc[[4, 5, 9]], [0.8922, 0.9588, 0.9997], atol=1e-4)
    multipliers = [capital_multiplier(x) for x in (0, 4, 5, 6, 7, 8, 9, 10, 30)]
    assert multipliers == [3.0, 3.0, 3.4, 3.5, 3.65, 3.75, 3.85, 4.0, 4.0]


def test_rolling_and_block_windows():
    hits = pd.DataFrame({"M": np.zeros(600, dtype=bool)}, index=pd.bdate_range("2020-01-01", periods=600))
    hits.iloc[-10:] = True
    assert block_counts(hits, 250)["M"].tolist() == [0, 10]
    zones = rolling_zones(hits)
    assert (len(zones), zones["M"].iloc[-1]) == (351, "Red")
    assert zone_shares(zones).loc["M"].sum() == pytest.approx(1.0)


def test_quantile_loss_is_lowest_at_the_true_quantile():
    losses = pd.Series(np.random.default_rng(0).standard_normal(200_000))
    candidates = pd.DataFrame({q: np.full(len(losses), q) for q in (1.8, 2.326, 3.0)})
    assert quantile_loss(losses, candidates, 0.99).mean().idxmin() == 2.326


def test_diebold_mariano():
    rng = np.random.default_rng(0)
    a, noise = pd.Series(rng.standard_normal(2000)), pd.Series(rng.standard_normal(2000))
    expected = -noise.mean() / (noise.std(ddof=0) / np.sqrt(2000))
    assert diebold_mariano(a, a + noise, 0).statistic == pytest.approx(expected)
    assert diebold_mariano(a, a + 0.5 + noise).statistic < -5
