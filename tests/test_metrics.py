import numpy as np
import pytest

from proteinatlas.metrics import risk_coverage, spearman_with_ci


def test_spearman_perfect():
    x = np.arange(50, dtype=float)
    rho, lo, hi = spearman_with_ci(x, x, n_boot=200)
    assert rho == pytest.approx(1.0)
    assert lo <= rho <= hi


def test_spearman_insufficient():
    rho, lo, hi = spearman_with_ci([1, 2, 3], [3, 2, 1], min_n=30)
    assert np.isfinite(rho)
    assert np.isnan(lo)


def test_risk_coverage_all_correct():
    cov, risk, aurc = risk_coverage([0.9, 0.8, 0.7], [1, 1, 1])
    assert risk[-1] == 0.0 and aurc == pytest.approx(0.0)


def test_risk_coverage_all_wrong():
    cov, risk, aurc = risk_coverage([0.9, 0.8, 0.7], [0, 0, 0])
    assert risk[-1] == pytest.approx(1.0)


def test_risk_coverage_orders_by_confidence():
    cov, risk, aurc = risk_coverage([0.1, 0.9], [0, 1])
    assert risk[0] == pytest.approx(0.0)
