import numpy as np
import pytest
from scipy import stats

from var_engine.models import (
    CopulaMargins, HistoricalSimulation, IndependentStocks, MonteCarlo, VarianceCovariance, empirical_risk,
    equal_weight_covariance, ewma_covariance, fit_dof, normal_risk, simulation_error, student_t_loglik,
)

LEVELS = [0.95, 0.99]


def simulated(distribution, covariance, dof=None, n=1_000_000, seed=5):
    model = MonteCarlo(distribution, n)
    model.dof = dof
    if distribution == "gauss-copula":
        model.margins = CopulaMargins(dof)
    return model.simulate(covariance, np.random.default_rng(seed))


def test_normal_risk_known_values():
    assert normal_risk(1.0, 0.95).var == pytest.approx(1.644854, abs=1e-6)
    assert normal_risk(1.0, 0.95).es == pytest.approx(2.062713, abs=1e-6)
    assert normal_risk(1.0, 0.99).var == pytest.approx(2.326348, abs=1e-6)
    assert normal_risk(1.0, 0.99).es == pytest.approx(2.665214, abs=1e-6)


def test_empirical_risk_is_the_sixth_worst_of_500():
    risk = empirical_risk(np.random.default_rng(0).permutation(np.arange(1, 501)), 0.99)
    assert (risk.var, risk.es) == (495, pytest.approx(498))


def test_empirical_risk_with_fractional_tail():
    risk = empirical_risk(np.arange(1, 251), 0.99)
    assert (risk.var, risk.es) == (248, pytest.approx((250 + 249 + 0.5 * 248) / 2.5))


def test_empirical_risk_needs_enough_observations():
    with pytest.raises(ValueError):
        empirical_risk(np.arange(50), 0.99)


def test_equal_weight_covariance_has_no_mean_correction():
    returns = np.array([[0.01, 0.02], [0.03, -0.01]])
    expected = np.array([[0.0005, -0.00005], [-0.00005, 0.00025]])
    np.testing.assert_allclose(equal_weight_covariance(returns), expected)


def test_independent_stocks_ignore_the_correlations(weights):
    data = np.array([[0.01, 0.01, 0.01], [-0.01, -0.01, -0.01]])
    independent = IndependentStocks().estimate(data, weights, [0.99])[0.99].var
    correlated = VarianceCovariance().estimate(data, weights, [0.99])[0.99].var
    assert independent == pytest.approx(correlated * np.sqrt((weights**2).sum()))


def test_ewma_covariance_matches_the_recursion(prices):
    data = prices.pct_change().iloc[1:].to_numpy()
    recursive = np.outer(data[0], data[0])
    for row in data[1:]:
        recursive = 0.94 * recursive + 0.06 * np.outer(row, row)
    np.testing.assert_allclose(ewma_covariance(data, 0.94), recursive, rtol=1e-8)


def test_normal_monte_carlo_converges_to_variance_covariance(prices, weights):
    data = prices.pct_change().iloc[1:].to_numpy()
    closed = VarianceCovariance().estimate(data, weights, LEVELS)
    drawn = MonteCarlo("normal", 1_000_000).estimate(data, weights, LEVELS, np.random.default_rng(5))
    for level in LEVELS:
        assert drawn[level].var == pytest.approx(closed[level].var, rel=0.01)
        assert drawn[level].es == pytest.approx(closed[level].es, rel=0.01)


def test_simulation_error_falls_with_the_square_root_of_the_draws(prices, weights):
    data = prices.pct_change().iloc[1:].to_numpy()
    errors = simulation_error(data, weights, [0.95], [1_000, 100_000])[0.95]
    assert errors[1_000] / errors[100_000] == pytest.approx(10, rel=0.4)


def test_monte_carlo_is_reproducible(prices, weights):
    data = prices.pct_change().iloc[1:].to_numpy()
    runs = [MonteCarlo("student-t").estimate(data, weights, LEVELS, np.random.default_rng(10)) for _ in range(2)]
    assert runs[0] == runs[1]


def test_student_t_simulation_matches_the_exact_quantile(covariance, weights):
    losses = -simulated("student-t", covariance, 5.0) @ weights
    sigma = np.sqrt(weights @ covariance @ weights)
    exact = sigma * np.sqrt(3 / 5) * stats.t.ppf(0.99, 5.0)
    assert empirical_risk(losses, 0.99).var == pytest.approx(exact, rel=0.01)


def test_likelihood_and_degrees_of_freedom(covariance):
    data = simulated("student-t", covariance, 6.0, n=200)
    expected = stats.multivariate_t(shape=covariance * 4 / 6, df=6).logpdf(data).sum()
    assert student_t_loglik(6.0, data, covariance) == pytest.approx(expected)
    assert fit_dof(simulated("student-t", covariance, 5.0, n=20_000)) == pytest.approx(5.0, abs=0.5)
    assert fit_dof(simulated("normal", covariance, n=20_000)) > 50


def test_the_two_copulas_differ_only_in_the_dependence(covariance):
    dof = 6.0
    student, gauss = simulated("student-t", covariance, dof), simulated("gauss-copula", covariance, dof)
    np.testing.assert_allclose(np.cov(gauss.T), covariance, atol=0.02 * covariance.max())
    np.testing.assert_allclose(np.quantile(gauss, 0.01, axis=0), np.quantile(student, 0.01, axis=0), rtol=0.02)

    def joint_crashes(sample):
        limits = np.quantile(sample, 0.002, axis=0)
        return ((sample[:, 0] < limits[0]) & (sample[:, 2] < limits[2])).mean()

    assert joint_crashes(student) > 1.5 * joint_crashes(gauss)


@pytest.mark.parametrize("model", [
    VarianceCovariance(), VarianceCovariance(0.94), HistoricalSimulation(),
    IndependentStocks(), MonteCarlo("normal"), MonteCarlo("student-t"), MonteCarlo("gauss-copula"),
], ids=lambda m: m.name)
def test_es_is_above_var_and_risk_scales_with_the_exposure(model, prices, weights):
    data = prices.pct_change().iloc[1:].to_numpy()
    risk = model.estimate(data, weights, LEVELS, np.random.default_rng(3))
    assert 0 < risk[0.95].var < risk[0.99].var < risk[0.99].es
    scaled = model.estimate(data, 10 * weights, LEVELS, np.random.default_rng(3))
    assert scaled[0.99].var == pytest.approx(10 * risk[0.99].var)
