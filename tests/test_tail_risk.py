import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.integrate import quad

from var_engine.config import load_config
from var_engine.models import HistoricalSimulation, empirical_risk
from var_engine.paper_models import fit_student_t
from var_engine.portfolio import BuyAndHold
from var_engine.tail_risk import (
    crossing_level, current_weight_losses, discrete_risk, equivalence_table, equivalent_es_level, fit_centred_t,
    ratio_table, rolling_t_parameters, standard_t_risk, student_t_forecasts, subadditivity_ratios, two_loans, unit_risk,
)

WINDOW = 250


def average_quantile(quantile, level):
    return quad(quantile, level, 1.0, limit=200)[0] / (1.0 - level)


def test_student_t_risk_against_tables_and_integration():
    var, es = standard_t_risk(5.0, 0.99)
    assert var == pytest.approx(3.365, abs=5e-4)
    assert es == pytest.approx(average_quantile(lambda u: stats.t.ppf(u, 5.0), 0.99), rel=1e-6)


def test_unit_risk_has_unit_variance():
    scaled = stats.t(4.0, scale=np.sqrt(0.5))
    assert scaled.var() == pytest.approx(1.0)
    assert unit_risk(0.975, 4.0).var == pytest.approx(scaled.ppf(0.975))
    assert unit_risk(0.975, 4.0).es == pytest.approx(average_quantile(scaled.ppf, 0.975), rel=1e-6)


def test_ratio_reaches_the_limit_only_for_fat_tails():
    for dof in (3.0, 5.0):
        risk = unit_risk(1.0 - 1e-10, dof)
        assert risk.es / risk.var == pytest.approx(dof / (dof - 1.0), rel=2e-3)
    ratios = ratio_table([0.95, 0.99, 0.9999], [3, 5]).drop(columns="limit")
    assert (ratios.diff(axis=1).iloc[:, 1:] < 0).all().all()
    normal = unit_risk(1.0 - 1e-10)
    assert 1.0 < normal.es / normal.var < 1.03


def test_basel_levels_agree_only_for_the_normal():
    table = equivalence_table([3, 5, 10, 1000])
    assert table.loc["Normal", "var_99"] == pytest.approx(2.3263, abs=1e-4)
    assert table.loc["Normal", "es_975"] == pytest.approx(2.3378, abs=1e-4)
    assert table["ratio"].iloc[1:].is_monotonic_decreasing
    assert table["ratio"].iloc[-1] == pytest.approx(table["ratio"].iloc[0], abs=1e-3)


def test_equivalent_level_and_crossings():
    level = equivalent_es_level(0.99, 4.0)
    assert average_quantile(lambda u: stats.t.ppf(u, 4.0), level) == pytest.approx(stats.t.ppf(0.99, 4.0), rel=1e-6)
    crossing = crossing_level(4.0, "var")
    assert np.sqrt(0.5) * stats.t.ppf(crossing, 4.0) == pytest.approx(stats.norm.ppf(crossing))
    assert crossing_level(4.0, "es") < crossing
    assert unit_risk(0.95, 4.0).var < unit_risk(0.95).var
    assert unit_risk(0.99, 4.0).var > unit_risk(0.99).var


def test_two_loans_by_hand():
    table = two_loans(0.008, 100, 0.99)
    assert table["VaR"].tolist() == [0.0, 0.0, 100.0]
    default_both = 0.008**2
    assert table["ES"].tolist() == pytest.approx([80.0, 160.0, (200 * default_both + 100 * (0.01 - default_both)) / 0.01])


def test_discrete_risk_agrees_with_the_empirical_one():
    sample = np.random.default_rng(0).standard_normal(500)
    discrete, empirical = discrete_risk(sample, np.full(500, 1 / 500), 0.975), empirical_risk(sample, 0.975)
    assert discrete.es == pytest.approx(empirical.es)


def test_window_losses_use_the_current_weights_and_the_past(prices):
    portfolio = BuyAndHold(prices, 1000)
    returns, weights = portfolio.asset_returns, portfolio.opening_weights
    losses = current_weight_losses(returns, weights, WINDOW)
    day = 30
    history = returns.iloc[day:day + WINDOW].to_numpy()
    expected = HistoricalSimulation().estimate(history, weights.iloc[WINDOW + day].to_numpy(), [0.99])[0.99]
    assert losses.index.equals(returns.index[WINDOW:])
    assert empirical_risk(losses.iloc[day].to_numpy(), 0.99).var == pytest.approx(expected.var)


def test_centred_fit_is_the_maximum_likelihood():
    samples = 0.01 * np.random.default_rng(4).standard_t([[3.0], [5.0], [9.0]], (3, 500))
    dof, scale = fit_centred_t(samples)
    for i, row in enumerate(samples):
        expected_dof, _, expected_scale = stats.t.fit(row, floc=0.0)
        assert dof[i] == pytest.approx(expected_dof, rel=2e-3)
        assert scale[i] == pytest.approx(expected_scale, rel=1e-3)


def test_centred_fit_agrees_with_the_one_of_the_paper():
    sample = 0.01 * np.random.default_rng(2).standard_t(4, 50_000)
    (dof,), (scale,) = fit_centred_t(sample[None, :])
    paper_dof, _, paper_scale = fit_student_t(sample)
    assert (dof, scale) == (pytest.approx(paper_dof, rel=1e-3), pytest.approx(paper_scale, rel=1e-3))


def test_fit_stays_inside_the_bounds():
    rng = np.random.default_rng(6)
    dof, _ = fit_centred_t(np.vstack([rng.standard_t(1.2, 2000), rng.standard_normal(2000)]))
    assert dof[0] == pytest.approx(2.1, abs=1e-6)
    assert dof[1] > 20


def test_forecasts_follow_the_parameters(prices):
    portfolio = BuyAndHold(prices, 1000)
    parameters = rolling_t_parameters(current_weight_losses(portfolio.asset_returns, portfolio.opening_weights, WINDOW))
    forecasts = student_t_forecasts(parameters, [0.99])
    dof, scale = parameters.iloc[7]
    assert forecasts.iloc[7, 0] == pytest.approx(stats.t.ppf(0.99, dof, scale=scale))
    assert (forecasts.xs("ES", axis=1, level="measure") > forecasts.xs("VaR", axis=1, level="measure")).all().all()


def test_es_is_subadditive_and_perfect_dependence_gives_one(prices):
    portfolio = BuyAndHold(prices, 1000)
    ratios = subadditivity_ratios(portfolio.asset_returns, portfolio.opening_weights, WINDOW, 0.975)
    assert ratios.xs("ES", axis=1, level=1).to_numpy().max() <= 1.0 + 1e-12
    same = pd.DataFrame({"A": prices["A"], "B": 2.0 * prices["A"]})
    copies = BuyAndHold(same, 1000)
    np.testing.assert_allclose(subadditivity_ratios(copies.asset_returns, copies.opening_weights, WINDOW, 0.975), 1.0)


def test_config_levels_include_the_ones_of_basel():
    assert {0.975, 0.99} <= set(load_config()["tail_risk"]["levels"])
