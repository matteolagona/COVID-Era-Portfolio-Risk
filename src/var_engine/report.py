from __future__ import annotations

import pandas as pd

from var_engine.backtest import diebold_mariano, quantile_loss, var_forecasts, violations
from var_engine.coverage import conditional_coverage_test, independence_test, kupiec_test
from var_engine.traffic_light import (
    block_counts,
    capital_multiplier,
    rolling_zones,
    traffic_light_zone,
    zone_shares,
)


def coverage_table(hits_by_level: dict[float, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for level, hits in hits_by_level.items():
        for model in hits:
            kupiec = kupiec_test(int(hits[model].sum()), len(hits), level)
            independence = independence_test(hits[model])
            joint = conditional_coverage_test(hits[model], level)
            rows.append(
                {
                    "level": level,
                    "model": model,
                    "violations": int(hits[model].sum()),
                    "expected": len(hits) * (1.0 - level),
                    "LR_POF": kupiec.statistic,
                    "p_POF": kupiec.p_value,
                    "LR_IND": independence.statistic,
                    "p_IND": independence.p_value,
                    "LR_CC": joint.statistic,
                    "p_CC": joint.p_value,
                    "result": "Pass" if kupiec.p_value >= 0.05 else "Fail",
                }
            )
    return pd.DataFrame(rows).set_index(["level", "model"])


def traffic_light_table(hits: pd.DataFrame, n_days: int, level: float) -> pd.DataFrame:
    latest = hits.tail(n_days).sum()
    rolling = zone_shares(rolling_zones(hits, n_days, level)).add_prefix("rolling_")
    blocks = block_counts(hits, n_days).apply(
        lambda column: column.map(lambda x: traffic_light_zone(x, n_days, level))
    )
    block_zones = blocks.apply(lambda column: column.value_counts()).reindex(
        ["Green", "Yellow", "Red"]
    ).fillna(0).astype(int).T.add_prefix("blocks_")
    return pd.DataFrame(
        {
            "latest_violations": latest,
            "latest_zone": latest.map(lambda x: traffic_light_zone(x, n_days, level)),
            "latest_multiplier": latest.map(capital_multiplier),
        }
    ).join(rolling).join(block_zones)


def stress_table(
    losses: pd.Series, forecasts: pd.DataFrame, level: float, periods: dict[str, list[str]]
) -> pd.DataFrame:
    hits = violations(losses, forecasts, level)
    inside = pd.Series(False, index=hits.index)
    rows = {}
    for name, (start, end) in periods.items():
        period = hits.loc[start:end]
        inside.loc[start:end] = True
        rows[name] = {"days": len(period), "expected": len(period) * (1.0 - level), **period.sum()}
    rest = hits[~inside]
    rows["All other days"] = {"days": len(rest), "expected": len(rest) * (1.0 - level), **rest.sum()}
    table = pd.DataFrame(rows).T
    integers = [c for c in table if c != "expected"]
    return table.astype({c: int for c in integers})


def shortfall_table(losses: pd.Series, forecasts: pd.DataFrame, levels: list[float]) -> pd.DataFrame:
    rows = []
    for level in levels:
        hits = violations(losses, forecasts, level)
        for model in hits:
            days = hits.index[hits[model]]
            realised = losses.loc[days].mean()
            forecast = forecasts.loc[days, (model, "ES", level)].mean()
            rows.append(
                {"level": level, "model": model, "realised": realised, "forecast_ES": forecast,
                 "ratio": realised / forecast}
            )
    return pd.DataFrame(rows).set_index(["level", "model"])


def accuracy_table(
    losses: pd.Series, forecasts: pd.DataFrame, level: float, benchmark: str
) -> pd.DataFrame:
    var = var_forecasts(forecasts, level)
    loss = quantile_loss(losses, var, level)
    rows = {}
    for model in loss:
        row = {"average_VaR": var[model].mean(), "quantile_loss": loss[model].mean()}
        if model != benchmark:
            test = diebold_mariano(loss[model], loss[benchmark])
            row |= {"DM": test.statistic, "p_value": test.p_value}
        rows[model] = row
    return pd.DataFrame(rows).T
