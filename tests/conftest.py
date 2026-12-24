import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def covariance():
    vols = np.array([0.012, 0.009, 0.02])
    corr = np.array([[1.0, -0.3, 0.5], [-0.3, 1.0, 0.1], [0.5, 0.1, 1.0]])
    return corr * np.outer(vols, vols)


@pytest.fixture
def weights():
    return np.array([0.5, 0.3, 0.2])


@pytest.fixture
def prices(covariance):
    returns = np.random.default_rng(1).multivariate_normal(np.zeros(3), covariance, size=400)
    values = 100 * np.cumprod(np.vstack([np.ones(3), 1 + returns]), axis=0)
    return pd.DataFrame(values, columns=["A", "B", "C"], index=pd.bdate_range("2020-01-01", periods=401))
