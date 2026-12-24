import numpy as np
import pandas as pd
import pytest
from scipy import stats

from var_engine.es_backtest import (
    es_backtest_table, estimated_rejection_rates, exceedance_residuals, lower_p_value, normal_draws, rejection_rates,
    residual_test, student_t_draws, window_draws, z2_statistic,
)
from var_engine.tail_risk import unit_risk


def test_z2_by_hand():
    losses = np.array([1.0, 3.0, -2.0, 5.0])
    assert z2_statistic(losses, 2.0, 4.0, 0.75) == pytest.approx(1 - (3 / 4 + 5 / 4) / (4 * 0.25))


def test_z2_has_mean_zero_under_the_model_and_falls_when_the_risk_is_too_low():
    draws = np.random.default_rng(0).standard_normal((4000, 500))
    risk = unit_risk(0.975)
    null = z2_statistic(draws, risk.var, risk.es, 0.975)
    assert null.mean() == pytest.approx(0.0, abs=0.02)
    assert z2_statistic(1.3 * draws, risk.var, risk.es, 0.975).mean() < -0.5


def test_z2_critical_value_of_acerbi_and_szekely():
    draws = np.random.default_rng(1).standard_normal((40_000, 250))
    risk = unit_risk(0.975)
    assert np.quantile(z2_statistic(draws, risk.var, risk.es, 0.975), 0.05) == pytest.approx(-0.70, abs=0.02)


def test_residual_test_against_scipy():
    residuals = np.random.default_rng(2).normal(0.1, 1.0, 400)
    result = residual_test(residuals, 20_000, np.random.default_rng(3))
    expected = stats.ttest_1samp(residuals, 0.0, alternative="greater")
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue, abs=0.01)
    assert np.isnan(residual_test(residuals[:1], 100, np.random.default_rng(0)).p_value)


def test_residuals_only_on_violation_days():
    losses, es = np.array([1.0, 3.0, 5.0]), np.array([4.0, 4.0, 4.0])
    assert exceedance_residuals(losses, np.array([2.0, 2.0, 5.0]), es) == pytest.approx([-0.25])


def test_p_value_is_never_zero():
    assert lower_p_value(-10.0, np.zeros(99)) == pytest.approx(0.01)
    assert lower_p_value(0.0, np.zeros(99)) == 1.0


def test_draws_follow_each_day():
    rng = np.random.default_rng(5)
    normal = normal_draws(pd.Series([1.0, 3.0]), 100_000, rng)
    np.testing.assert_allclose(normal.std(axis=0), [1.0, 3.0], rtol=0.01)
    parameters = pd.DataFrame({"dof": [4.0, 30.0], "scale": [2.0, 1.0]})
    student = student_t_draws(parameters, 200_000, rng)
    np.testing.assert_allclose(np.quantile(student, 0.95, axis=0), [2 * stats.t.ppf(0.95, 4), stats.t.ppf(0.95, 30)], rtol=0.02)
    windows = np.array([[1.0, 2.0], [10.0, 20.0]])
    drawn = window_draws(windows, 1000, rng)
    assert [set(np.unique(column)) for column in drawn.T] == [{1.0, 2.0}, {10.0, 20.0}]


def test_table_separates_a_true_and_a_false_model():
    rng = np.random.default_rng(8)
    index = pd.bdate_range("2015-01-01", periods=2000)
    losses = pd.Series(rng.standard_normal(2000), index=index)
    risk = unit_risk(0.975)
    columns = pd.MultiIndex.from_product([["True", "Low"], ["VaR", "ES"], [0.975]])
    forecasts = pd.DataFrame([[risk.var, risk.es, 0.7 * risk.var, 0.7 * risk.es]] * 2000, index, columns)
    draws = {name: normal_draws(pd.Series(scale, index), 2000, rng) for name, scale in (("True", 1.0), ("Low", 0.7))}
    table = es_backtest_table(losses, forecasts, draws, [0.975], 0.05, 2000, 1).loc[0.975]
    assert table.loc["True", "p_Z2"] > 0.05 > table.loc["Low", "p_Z2"]
    assert table.loc["Low", "Z2"] < table.loc["Low", "Z2_critical"]


def test_size_and_power():
    settings = dict(level=0.975, n_days=1000, n_runs=1000, n_simulations=2000, n_bootstrap=300, size=0.05)
    correct = rejection_rates(4.0, 4.0, **settings, rng=np.random.default_rng(10))
    normal = rejection_rates(4.0, None, **settings, rng=np.random.default_rng(11))
    assert correct["Z2"] == pytest.approx(0.05, abs=0.025)
    assert normal["residuals"] > 0.8


def test_estimated_rates_cover_every_model_and_level():
    rates = estimated_rejection_rates(5.0, [0.975, 0.99], 250, 250, 21, 5, 100, 100, 0.05, np.random.default_rng(12))
    assert rates.shape == (4, 3)
    assert rates.to_numpy().min() >= 0 and rates.to_numpy().max() <= 1
