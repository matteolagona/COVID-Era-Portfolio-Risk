from __future__ import annotations

from pathlib import Path

import pandas as pd

from var_engine.config import load_config, resolve_path


def download_prices(tickers: list[str], start: str, end: str, path: str | Path) -> pd.DataFrame:
    import yfinance as yf

    # yfinance excludes the end date
    last = pd.Timestamp(end) + pd.Timedelta(days=1)
    raw = yf.download(tickers, start=start, end=last, auto_adjust=False, progress=False)["Adj Close"]
    prices = raw[tickers].dropna()
    if prices.empty:
        raise ValueError("No price data could be downloaded.")
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).rename("date")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, float_format="%.6f")
    return prices


def load_prices(path: str | Path) -> pd.DataFrame:
    prices = pd.read_csv(path, index_col="date", parse_dates=["date"])
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("The dates of the snapshot must be sorted and unique.")
    if prices.isna().any().any():
        raise ValueError("The snapshot contains missing values.")
    return prices


def download_benchmark(ticker: str, rate_ticker: str, dates: pd.DatetimeIndex, path: str | Path) -> pd.DataFrame:
    import yfinance as yf

    # A few days before the start are needed if the first rate is missing
    start, last = dates[0] - pd.Timedelta(days=10), dates[-1] + pd.Timedelta(days=1)
    raw = yf.download([ticker, rate_ticker], start=start, end=last, auto_adjust=False, progress=False)["Close"]
    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None)
    benchmark = pd.DataFrame({"index": raw[ticker], "bill_rate": raw[rate_ticker].ffill()})
    benchmark = benchmark.reindex(dates).rename_axis("date")
    if benchmark.isna().any().any():
        raise ValueError("The benchmark is missing on some of the days of the portfolio.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    benchmark.to_csv(path, float_format="%.6f")
    return benchmark


def main() -> None:
    config = load_config()
    prices = download_prices(
        list(config["portfolio"]["sectors"]), config["data"]["start"], config["data"]["end"],
        resolve_path(config["data"]["snapshot"]),
    )
    benchmark = config["benchmark"]
    download_benchmark(benchmark["ticker"], benchmark["rate_ticker"], prices.index, resolve_path(benchmark["snapshot"]))
    print(f"Saved {len(prices)} days, from {prices.index[0].date()} to {prices.index[-1].date()}")


if __name__ == "__main__":
    main()
