import json
import re

import numpy as np
import pandas as pd
import pytest

from var_engine.config import load_config, resolve_path
from var_engine.dashboard import dashboard_payload, load_inputs, loss_histogram, write_dashboard


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def inputs(config):
    return load_inputs(config)


@pytest.fixture(scope="module")
def payload(inputs, config):
    return dashboard_payload(inputs, config)


def by_name(payload):
    return {p["name"]: p for p in payload["periods"]}


def test_every_period_is_present(payload, config):
    names = set(by_name(payload))
    assert {str(y) for y in range(2016, 2027)} | set(config["backtest"]["stress_periods"]) <= names
    years = [p for p in payload["periods"] if p["group"] == "Calendar years"]
    assert sum(p["days"] for p in years) == len(payload["dates"]) - 1


def test_series_are_aligned_with_the_dates(payload, inputs):
    for period in payload["periods"]:
        assert {len(s) for s in period["growth"] + period["drawdown"]} == {period["days"] + 1}
        assert payload["dates"][period["offset"]] == period["start"]
        assert payload["dates"][period["offset"] + period["days"]] == period["end"]
        value = inputs.portfolio.value
        assert period["growth"][0][-1] == pytest.approx(100 * value[period["end"]] / value[period["start"]], abs=0.01)
        assert sum(period["histogram"]["counts"]) == period["days"]


def test_contributions_sum_to_the_risk(payload):
    for period in payload["periods"]:
        for level, risk in period["risk"].items():
            table = pd.DataFrame(risk["stocks"]).set_index("name").astype(float)
            metrics = period["metrics"]["Portfolio"]
            assert table["weight"].sum() == pytest.approx(1, abs=1e-4)
            assert table["component_var"].sum() == pytest.approx(metrics[f"VaR normal {level}"], abs=1e-5)
            if metrics[f"ES historical {level}"] is None:
                assert table["component_es"].isna().all() and risk["tail_days"] < 1
            else:
                assert table["component_es"].sum() == pytest.approx(metrics[f"ES historical {level}"], abs=1e-5)
            if period["long_enough"]:
                assert table["alpha"].sum() == pytest.approx(period["variants"][0]["alpha"], abs=1e-5)


def test_short_periods_have_no_99_historical_risk(payload):
    covid = by_name(payload)["COVID-19 (Mar. 2020)"]
    metrics = covid["metrics"]["Portfolio"]
    assert metrics["VaR historical 99%"] is None and metrics["VaR historical 95%"] > 0
    assert metrics["Sharpe"] is None and covid["variants"][0]["alpha"] is None and covid["variants"][0]["beta"] > 0


def test_histogram_counts_all_the_losses():
    losses = pd.Series(np.random.default_rng(1).normal(0, 0.01, 500))
    edges, counts = loss_histogram(losses)
    assert counts.sum() == 500 and edges[0] <= losses.min() and edges[-1] >= losses.max()


def test_page_is_self_contained(payload, tmp_path):
    page = write_dashboard(payload, tmp_path / "dashboard.html").read_text(encoding="utf-8")
    embedded = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    assert json.loads(embedded) == payload
    links = set(re.findall(r'https?://[^"\s]+', page.replace(embedded, "")))
    assert links == {"http://www.w3.org/2000/svg"}
    assert not re.search(r"<(?:link|script)[^>]+(?:src|href)=", page)


def test_saved_page_is_up_to_date(payload):
    page = resolve_path("results/dashboard.html").read_text(encoding="utf-8")
    embedded = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    saved = json.loads(embedded)
    assert saved["dates"] == payload["dates"]
    for old, new in zip(saved["periods"], payload["periods"], strict=True):
        assert old["name"] == new["name"]
        for name, metrics in new["metrics"].items():
            assert old["metrics"][name] == pytest.approx(metrics, abs=1e-5)
