"""Ranking metrics with uncertainty, plus the risk-coverage curve."""
from __future__ import annotations

import numpy as np
from scipy import stats


def spearman_with_ci(x, y, n_boot: int = 1000, seed: int = 0, min_n: int = 30,
                     max_boot_n: int = 20000):
    """Spearman rho with a percentile bootstrap interval.

    When the sample is larger than max_boot_n the bootstrap runs on a random
    subsample of that size: resampling hundreds of thousands of points 1000
    times costs minutes and adds no precision at this scale.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan"), float("nan")
    rho = float(stats.spearmanr(x, y).correlation)
    if len(x) < min_n:
        return rho, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if len(x) > max_boot_n:
        keep = rng.choice(len(x), max_boot_n, replace=False)
        x, y = x[keep], y[keep]
    boot = np.empty(n_boot)
    n = len(x)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[i] = stats.spearmanr(x[idx], y[idx]).correlation
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return rho, float("nan"), float("nan")
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return rho, float(lo), float(hi)


def risk_coverage_from_scores(scores, dms, top_frac: float = 0.1):
    """Risk-coverage when "correct" means being in the true top-k.

    Confidence is the model score itself: the higher the score, the more we trust
    the mutant is worth testing. Returns (coverage list, risk list, aurc).
    """
    scores = np.asarray(scores, dtype=float)
    dms = np.asarray(dms, dtype=float)
    n = len(scores)
    if n < 10:
        return [], [], float("nan")
    k = max(1, int(n * top_frac))
    threshold = np.sort(dms)[-k]
    correct = (dms >= threshold).astype(float)
    order = np.argsort(-scores)
    acc = correct[order]
    cov = np.arange(1, n + 1) / n
    risk = 1.0 - np.cumsum(acc) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risk, cov) if hasattr(np, "trapezoid") else np.trapz(risk, cov))
    return cov.tolist(), risk.tolist(), aurc


def risk_coverage(conf, correct):
    """Sort by descending confidence; return (coverage, risk, aurc)."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    order = np.argsort(-conf)
    acc = correct[order]
    n = len(acc)
    cov = np.arange(1, n + 1) / n
    risk = 1.0 - np.cumsum(acc) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risk, cov)) if hasattr(np, "trapezoid") else float(np.trapz(risk, cov))
    return cov.tolist(), risk.tolist(), aurc