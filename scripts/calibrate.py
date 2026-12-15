"""Can a monotone calibration make ESM scores usable as probabilities?

Ranking metrics are invariant to monotone transforms, so calibration only buys
an interpretable probability. We report ECE and Brier under 5-fold grouped
cross-validation (groups = assays, so no assay leaks across folds).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

N_TRAIN = 20000
FOLDS = 5


def load(root: str) -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted(glob.glob(f"{root}/*.csv")):
        df = pd.read_csv(f).dropna(subset=["DMS_score", "score_esm"])
        if len(df) >= 200:
            cutoff = np.quantile(df["DMS_score"], 0.3)
            df = df.assign(y=(df["DMS_score"] <= cutoff).astype(float))
            out[Path(f).stem] = df
    return out


def fit_sigmoid(x: np.ndarray, y: np.ndarray):
    def nll(th):
        p = expit(th[0] * x + th[1])
        return -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))

    r = minimize(nll, np.array([-1.0, 0.0]), method="Nelder-Mead",
                 options={"maxiter": 200})
    return float(r.x[0]), float(r.x[1])


def ece(p, y, bins=10):
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def main():
    assays = load("reports/scored_all")
    keys = list(assays)
    rng = np.random.default_rng(0)
    fold_of = {k: i % FOLDS for i, k in enumerate(keys)}

    raw_p, cal_p, ys = [], [], []
    for fold in range(FOLDS):
        tr = [k for k in keys if fold_of[k] != fold]
        te = [k for k in keys if fold_of[k] == fold]
        xs = np.concatenate([assays[k]["score_esm"].to_numpy(float) for k in tr])
        ytr = np.concatenate([assays[k]["y"].to_numpy() for k in tr])
        if len(xs) > N_TRAIN:
            idx = rng.choice(len(xs), N_TRAIN, replace=False)
            xs, ytr = xs[idx], ytr[idx]
        a, b = fit_sigmoid(xs, ytr)
        for k in te:
            x = assays[k]["score_esm"].to_numpy(float)
            if len(x) > 3000:
                idx = rng.choice(len(x), 3000, replace=False)
                x = x[idx]
                yy = assays[k]["y"].to_numpy()[idx]
            else:
                yy = assays[k]["y"].to_numpy()
            raw_p.append(expit(-x))
            cal_p.append(expit(a * x + b))
            ys.append(yy)

    raw_p = np.concatenate(raw_p); cal_p = np.concatenate(cal_p); ys = np.concatenate(ys)
    out = {
        "assays": len(keys),
        "folds": FOLDS,
        "target": "bottom 30% DMS_score is positive",
        "raw": {"ece": round(ece(raw_p, ys), 4), "brier": round(float(np.mean((raw_p - ys) ** 2)), 4)},
        "calibrated": {"ece": round(ece(cal_p, ys), 4), "brier": round(float(np.mean((cal_p - ys) ** 2)), 4)},
    }
    print(json.dumps(out, indent=1))
    Path("reports/calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
