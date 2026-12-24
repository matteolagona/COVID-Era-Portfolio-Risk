from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import xlog1py, xlogy
from scipy.stats import chi2


@dataclass(frozen=True)
class TestResult:
    __test__ = False

    statistic: float
    p_value: float


def _bernoulli_loglik(ones: int, zeros: int, probability: float) -> float:
    return float(xlogy(ones, probability) + xlog1py(zeros, -probability))


def kupiec_test(n_violations: int, n_observations: int, level: float) -> TestResult:
    zeros = n_observations - n_violations
    observed = n_violations / n_observations
    statistic = 2.0 * (
        _bernoulli_loglik(n_violations, zeros, observed)
        - _bernoulli_loglik(n_violations, zeros, 1.0 - level)
    )
    statistic = max(statistic, 0.0)
    return TestResult(statistic, float(chi2.sf(statistic, 1)))


def independence_test(hits: np.ndarray) -> TestResult:
    hits = np.asarray(hits, dtype=int)
    previous, current = hits[:-1], hits[1:]
    n01 = int(((previous == 0) & (current == 1)).sum())
    n00 = int(((previous == 0) & (current == 0)).sum())
    n11 = int(((previous == 1) & (current == 1)).sum())
    n10 = int(((previous == 1) & (current == 0)).sum())
    if n10 + n11 == 0 or n01 + n11 == 0:
        return TestResult(float("nan"), float("nan"))

    pooled = (n01 + n11) / len(current)
    restricted = _bernoulli_loglik(n01 + n11, n00 + n10, pooled)
    unrestricted = _bernoulli_loglik(n01, n00, n01 / (n00 + n01)) + _bernoulli_loglik(
        n11, n10, n11 / (n10 + n11)
    )
    statistic = max(2.0 * (unrestricted - restricted), 0.0)
    return TestResult(statistic, float(chi2.sf(statistic, 1)))


def conditional_coverage_test(hits: np.ndarray, level: float) -> TestResult:
    hits = np.asarray(hits, dtype=int)
    statistic = (
        kupiec_test(int(hits.sum()), len(hits), level).statistic + independence_test(hits).statistic
    )
    return TestResult(statistic, float(chi2.sf(statistic, 2)))
