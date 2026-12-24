from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from var_engine.config import load_config, resolve_path
from var_engine.data import load_prices
from var_engine.models import equal_weight_covariance
from var_engine.performance import (
    MarketModel, alpha_contributions, daily_risk_free, drawdown_episodes, drawdowns, growth, market_model,
    performance_metrics, rebalanced_returns, sharpe_difference,
)
from var_engine.portfolio import BuyAndHold, component_es, component_var

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
PLACEHOLDER = "__DASHBOARD_DATA__"


@dataclass(frozen=True)
class Inputs:
    portfolio: BuyAndHold
    returns: pd.Series
    market: pd.Series
    risk_free: pd.Series
    variants: dict[str, pd.Series]


def load_inputs(config: dict) -> Inputs:
    prices = load_prices(resolve_path(config["data"]["snapshot"]))
    benchmark = load_prices(resolve_path(config["benchmark"]["snapshot"]))
    if not benchmark.index.equals(prices.index):
        raise ValueError("The benchmark and the prices must have the same dates.")
    amount = config["portfolio"]["investment_per_stock"]
    portfolio = BuyAndHold(prices, amount)
    returns = (-portfolio.losses).rename("Portfolio")
    variants = {"Buy and hold": returns}
    for name, excluded in config["performance"]["variants"].items():
        variants[name] = -BuyAndHold(prices.drop(columns=excluded), amount).losses
    variants["Equal weights, rebalanced monthly"] = rebalanced_returns(prices)
    return Inputs(
        portfolio, returns, benchmark["index"].pct_change().iloc[1:].rename(config["benchmark"]["name"]),
        daily_risk_free(benchmark["bill_rate"]), variants,
    )


def dashboard_periods(config: dict, dates: pd.DatetimeIndex) -> list[dict]:
    after_paper = pd.Timestamp(config["paper"]["out_of_sample"][1]) + pd.Timedelta(days=1)
    named = [
        ("Whole sample", "Sample", dates[0], dates[-1]),
        ("Estimation period of the paper", "Sample", *config["paper"]["in_sample"]),
        ("Test period of the paper", "Sample", *config["paper"]["out_of_sample"]),
        ("After the paper", "Sample", after_paper, dates[-1]),
    ]
    named += [(name, "Stress periods", *limits) for name, limits in config["backtest"]["stress_periods"].items()]
    named += [(str(y), "Calendar years", f"{y}-01-01", f"{y}-12-31") for y in dates.year.unique()]
    periods = []
    for name, group, start, end in named:
        inside = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
        periods.append({"name": name, "group": group, "dates": inside})
    return periods


def risk_contributions(contributions: pd.DataFrame, weights: pd.DataFrame, level: float) -> pd.DataFrame:
    # Each column is already weight times return, hence every exposure is equal to 1
    ones = pd.Series(1.0, index=contributions.columns)
    var = component_var(ones, equal_weight_covariance(contributions.to_numpy()), level)
    table = pd.DataFrame({"weight": weights.mean(), "component_var": var["component_var"]})
    try:
        table["component_es"] = component_es(contributions, level)
    except ValueError:
        table["component_es"] = np.nan
    for name in ("var", "es"):
        table[f"share_of_{name}"] = table[f"component_{name}"] / table[f"component_{name}"].sum()
    return table


def model_summary(model: MarketModel, confidence: float, long_enough: bool) -> dict[str, float]:
    alpha, beta = model.interval("alpha", confidence), model.interval("beta", confidence)
    summary = {"beta": model.beta, "beta_low": beta[0], "beta_high": beta[1], "r_squared": model.r_squared}
    names = ("alpha", "alpha_low", "alpha_high", "alpha_p")
    values = (model.alpha, *alpha, model.alpha_p_value) if long_enough else (np.nan,) * 4
    return summary | dict(zip(names, values))


def metrics_table(inputs: Inputs, dates: pd.DatetimeIndex, config: dict) -> pd.DataFrame:
    settings = config["performance"]
    return pd.DataFrame(
        {
            series.name: performance_metrics(
                series.loc[dates], inputs.risk_free, config["risk"]["levels"], settings["min_days"],
                settings["trading_days"],
            )
            for series in (inputs.returns, inputs.market)
        }
    )


def variants_table(inputs: Inputs, dates: pd.DatetimeIndex, config: dict) -> pd.DataFrame:
    settings = config["performance"]
    risk_free = inputs.risk_free.loc[dates]
    market = inputs.market.loc[dates] - risk_free
    rows = {}
    for name, series in inputs.variants.items():
        model = market_model(series.loc[dates] - risk_free, market, settings["trading_days"])
        rows[name] = model_summary(model, settings["confidence"], len(dates) >= settings["min_days"])
    return pd.DataFrame(rows).T


def loss_histogram(losses: pd.Series, n_bins: int = 60) -> tuple[np.ndarray, np.ndarray]:
    step = next(s for s in (0.001, 0.0025, 0.005, 0.01) if (losses.max() - losses.min()) / s <= n_bins)
    low, high = np.floor(losses.min() / step), np.ceil(losses.max() / step)
    edges = np.arange(low, high + 1) * step
    return edges, np.histogram(losses, bins=edges)[0]


def _clean(value, digits: int = 6):
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def _records(table: pd.DataFrame) -> list[dict]:
    return [
        {"name": str(name), **{column: _clean(value) for column, value in row.items()}}
        for name, row in table.astype(object).iterrows()
    ]


def period_payload(inputs: Inputs, period: dict, config: dict) -> dict:
    dates, settings = period["dates"], config["performance"]
    all_dates = inputs.portfolio.prices.index
    returns = inputs.returns.loc[inputs.returns.index.intersection(dates)]
    dates = returns.index
    first = all_dates.get_loc(dates[0])
    market, risk_free = inputs.market.loc[dates], inputs.risk_free.loc[dates]
    contributions = inputs.portfolio.loss_contributions.loc[dates]
    weights = inputs.portfolio.opening_weights.loc[dates]
    long_enough = len(dates) >= settings["min_days"]

    alphas = alpha_contributions(
        inputs.portfolio.asset_returns.loc[dates], weights, risk_free, market - risk_free, settings["trading_days"]
    )
    edges, counts = loss_histogram(-returns)
    risk = {}
    for level in config["risk"]["levels"]:
        table = risk_contributions(contributions, weights, level)
        table["alpha"] = alphas["alpha"] if long_enough else np.nan
        risk[f"{level:.0%}"] = {"tail_days": int(round(len(dates) * (1 - level), 9)), "stocks": _records(table)}
    test = sharpe_difference(returns - risk_free, market - risk_free, settings["trading_days"])
    return {
        "name": period["name"],
        "group": period["group"],
        "start": _clean(all_dates[first - 1]),
        "first": _clean(dates[0]),
        "end": _clean(dates[-1]),
        "days": len(dates),
        "offset": first - 1,
        "long_enough": long_enough,
        "metrics": {
            name: {k: _clean(v) for k, v in column.items()}
            for name, column in metrics_table(inputs, dates, config).items()
        },
        "variants": _records(variants_table(inputs, dates, config)),
        "sharpe_p": _clean(test["p_value"]) if long_enough else None,
        "risk": risk,
        "histogram": {"edges": [_clean(e) for e in edges], "counts": [int(c) for c in counts]},
        "episodes": _records(drawdown_episodes(returns, all_dates[first - 1], settings["worst_drawdowns"])),
        "growth": [[round(100 * v, 2) for v in growth(s)] for s in (returns, market)],
        "drawdown": [[0.0, *(round(100 * v, 2) for v in drawdowns(s))] for s in (returns, market)],
    }


def dashboard_payload(inputs: Inputs, config: dict) -> dict:
    dates = inputs.portfolio.prices.index
    return {
        "benchmark": config["benchmark"]["name"],
        "levels": [f"{level:.0%}" for level in config["risk"]["levels"]],
        "min_days": config["performance"]["min_days"],
        "confidence": f"{config['performance']['confidence']:.0%}",
        "dates": [_clean(d) for d in dates],
        "periods": [period_payload(inputs, p, config) for p in dashboard_periods(config, dates)],
    }


def write_dashboard(payload: dict, path: str | Path) -> Path:
    # "</" could close the script element before its end
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        raise ValueError("The template must contain the placeholder once.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace(PLACEHOLDER, data), encoding="utf-8", newline="\n")
    return path


def main() -> None:
    config = load_config()
    path = write_dashboard(dashboard_payload(load_inputs(config), config), resolve_path("results/dashboard.html"))
    print(f"Saved {path.name}, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
