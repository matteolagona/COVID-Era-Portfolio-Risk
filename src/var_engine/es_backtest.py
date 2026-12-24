from __future__ import annotations

import numpy as np
import pandas as pd

from var_engine.config import load_config, resolve_path
from var_engine.coverage import TestResult, kupiec_test
from var_engine.tail_risk import (
    PARAMETRIC_T, distribution_name, rolling_t_parameters, rolling_windows, row_risk, student_t_forecasts, unit_risk,
    unit_scale,
)

TESTS = ["Z2", "residuals", "Kupiec"]


def normal_draws(volatility: pd.Series, n_simulations: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((n_simulations, len(volatility))) * volatility.to_numpy()


def student_t_draws(parameters: pd.DataFrame, n_simulations: int, rng: np.random.Generator) -> np.ndarray:
    dof, scale = parameters["dof"].to_numpy(), parameters["scale"].to_numpy()
    return rng.standard_t(dof, (n_simulations, len(dof))) * scale


def window_draws(window_losses: np.ndarray, n_simulations: int, rng: np.random.Generator) -> np.ndarray:
    n_days, n_losses = window_losses.shape
    return window_losses[np.arange(n_days), rng.integers(n_losses, size=(n_simulations, n_days))]


def z2_statistic(losses: np.ndarray, var, es, level: float) -> np.ndarray:
    return 1.0 - np.where(losses > var, losses / es, 0.0).mean(axis=-1) / (1.0 - level)


def lower_p_value(statistic: float, simulated: np.ndarray) -> float:
    return float((1 + (simulated <= statistic).sum()) / (1 + len(simulated)))


def exceedance_residuals(losses: np.ndarray, var, es) -> np.ndarray:
    return (losses / es - 1.0)[losses > var]


def residual_test(residuals: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> TestResult:
    n = len(residuals)
    if n < 2:
        return TestResult(float("nan"), float("nan"))

    def t_statistic(sample):
        spread = sample.std(axis=-1, ddof=1)
        # A resample with a single repeated value has no spread and is counted as zero
        return np.sqrt(n) * sample.mean(axis=-1) / np.where(spread > 0, spread, np.inf)

    statistic = float(t_statistic(residuals))
    centred = residuals - residuals.mean()
    resampled = t_statistic(centred[rng.integers(n, size=(n_bootstrap, n))])
    return TestResult(statistic, lower_p_value(-statistic, -resampled))


def es_backtest_table(
    losses: pd.Series, forecasts: pd.DataFrame, draws: dict[str, np.ndarray], levels: list[float],
    size: float, n_bootstrap: int, seed: int,
) -> pd.DataFrame:
    observed = losses.loc[forecasts.index].to_numpy()
    rows = {}
    for level in levels:
        for model, simulated in draws.items():
            var, es = (forecasts[(model, measure, level)].to_numpy() for measure in ("VaR", "ES"))
            z2, null = float(z2_statistic(observed, var, es, level)), z2_statistic(simulated, var, es, level)
            residuals = exceedance_residuals(observed, var, es)
            mean_test = residual_test(residuals, n_bootstrap, np.random.default_rng(seed))
            rows[(level, model)] = {
                "Z2": z2, "Z2_critical": np.quantile(null, size), "Z2_upper": np.quantile(null, 1.0 - size),
                "p_Z2": lower_p_value(z2, null), "mean_residual": residuals.mean(),
                "t_residual": mean_test.statistic, "p_residual": mean_test.p_value,
            }
    return pd.DataFrame(rows).T.rename_axis(["level", "model"])


def _rejections(losses, var, es, level: float, null: np.ndarray, size: float, n_bootstrap: int, rng) -> list[bool]:
    p_values = (
        lower_p_value(z2_statistic(losses, var, es, level), null),
        residual_test(exceedance_residuals(losses, var, es), n_bootstrap, rng).p_value,
        kupiec_test(int((losses > var).sum()), len(losses), level).p_value,
    )
    return [p <= size for p in p_values]


def rejection_rates(
    true_dof: float | None, model_dof: float | None, level: float, n_days: int, n_runs: int,
    n_simulations: int, n_bootstrap: int, size: float, rng: np.random.Generator,
) -> pd.Series:
    def draw(dof, n):
        shape = (n, n_days)
        return rng.standard_normal(shape) if dof is None else unit_scale(dof) * rng.standard_t(dof, shape)

    risk = unit_risk(level, model_dof)
    null = z2_statistic(draw(model_dof, n_simulations), risk.var, risk.es, level)
    results = [
        _rejections(row, risk.var, risk.es, level, null, size, n_bootstrap, rng) for row in draw(true_dof, n_runs)
    ]
    return pd.Series(np.mean(results, axis=0), index=TESTS)


def estimated_rejection_rates(
    true_dof: float, levels: list[float], n_days: int, window: int, refit_days: int, n_runs: int,
    n_simulations: int, n_bootstrap: int, size: float, rng: np.random.Generator,
) -> pd.DataFrame:
    history = "Historical Simulation"
    blocks = np.arange(n_days) // refit_days
    results = {(model, level): [] for model in (PARAMETRIC_T, history) for level in levels}
    for _ in range(n_runs):
        path = rng.standard_t(true_dof, window + n_days)
        windows = rolling_windows(path, window)[::refit_days]
        parameters = rolling_t_parameters(pd.DataFrame(windows)).iloc[blocks]
        draws = {
            PARAMETRIC_T: student_t_draws(parameters, n_simulations, rng),
            history: window_draws(windows[blocks], n_simulations, rng),
        }
        for level in levels:
            risks = {
                PARAMETRIC_T: student_t_forecasts(parameters, [level]).to_numpy().T,
                history: row_risk(windows, level)[:, blocks],
            }
            for model, (var, es) in risks.items():
                null = z2_statistic(draws[model], var, es, level)
                results[(model, level)].append(
                    _rejections(path[window:], var, es, level, null, size, n_bootstrap, rng)
                )
    return pd.DataFrame({key: np.mean(value, axis=0) for key, value in results.items()}, index=TESTS).T


def validation_table(config: dict) -> pd.DataFrame:
    risk, settings = config["risk"], config["tail_risk"]
    checks, levels = settings["validation"], settings["validation"]["levels"]
    rng = np.random.default_rng(risk["seed"])
    shared = (checks["n_simulations"], checks["n_bootstrap"], settings["size"], rng)
    dof = checks["dof"]
    rows = {}
    for truth, model in ((None, None), (dof, dof), (dof, None)):
        for n_days in checks["days"]:
            for level in levels:
                key = (distribution_name(truth), distribution_name(model), "known", n_days, level)
                rows[key] = rejection_rates(truth, model, level, n_days, checks["runs"], *shared)
    n_days = max(checks["days"])
    estimated = estimated_rejection_rates(
        dof, levels, n_days, risk["window"], risk["dof_refit_days"], checks["estimated_runs"], *shared
    )
    for (model, level), rates in estimated.iterrows():
        rows[(distribution_name(dof), model, "estimated", n_days, level)] = rates
    return pd.DataFrame(rows).T.rename_axis(["truth", "model", "parameters", "days", "level"])


def main() -> None:
    table = validation_table(load_config())
    table.to_csv(resolve_path("results/tables/es_test_validation.csv"))
    print(table.round(3))


if __name__ == "__main__":
    main()
