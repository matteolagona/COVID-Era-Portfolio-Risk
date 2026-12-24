from __future__ import annotations

import pandas as pd
from scipy.stats import binom

ZONES = ["Green", "Yellow", "Red"]
YELLOW_START = 0.95
RED_START = 0.9999
BASE_MULTIPLIER = 3.0
# Basel Committee (1996), valid only for 250 days at the 99% level
PLUS_FACTORS = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}


def traffic_light_zone(n_violations: int, n_days: int = 250, level: float = 0.99) -> str:
    probability = binom.cdf(n_violations, n_days, 1.0 - level)
    if probability >= RED_START:
        return "Red"
    return "Yellow" if probability >= YELLOW_START else "Green"


def capital_multiplier(n_violations: int) -> float:
    if n_violations <= 4:
        return BASE_MULTIPLIER
    return BASE_MULTIPLIER + PLUS_FACTORS.get(n_violations, 1.0)


def zone_table(n_days: int = 250, level: float = 0.99, max_violations: int = 11) -> pd.DataFrame:
    counts = range(max_violations + 1)
    return pd.DataFrame(
        {
            "cumulative_probability": [binom.cdf(x, n_days, 1.0 - level) for x in counts],
            "zone": [traffic_light_zone(x, n_days, level) for x in counts],
            "multiplier": [capital_multiplier(x) for x in counts],
        },
        index=pd.Index(counts, name="violations"),
    )


def rolling_zones(hits: pd.DataFrame, n_days: int = 250, level: float = 0.99) -> pd.DataFrame:
    counts = hits.astype(int).rolling(n_days).sum().dropna().astype(int)
    lookup = {x: traffic_light_zone(x, n_days, level) for x in range(n_days + 1)}
    return counts.apply(lambda column: column.map(lookup))


def block_counts(hits: pd.DataFrame, n_days: int = 250) -> pd.DataFrame:
    n_blocks = len(hits) // n_days
    recent = hits.iloc[len(hits) - n_blocks * n_days:].astype(int)
    labels = [recent.index[(i // n_days + 1) * n_days - 1] for i in range(len(recent))]
    return recent.groupby(pd.Index(labels, name="window_end")).sum()


def zone_shares(zones: pd.DataFrame) -> pd.DataFrame:
    shares = zones.apply(lambda column: column.value_counts(normalize=True))
    return shares.reindex(ZONES).fillna(0.0).T
