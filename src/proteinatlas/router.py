"""Build the reliability map and evaluate scorer routing with risk-coverage."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .buckets import bucket_of, length_bucket
from .metrics import risk_coverage_from_scores, spearman_with_ci

MIN_N = 30
MIN_RHO = 0.2
MIN_MUTANTS_FOR_AURC = 50


def _vector_buckets(df: pd.DataFrame, seq_len: int, by: str) -> pd.Series:
    """Vectorised bucket labels; avoids iterrows over millions of mutants."""
    muts = df["mutant"].astype(str)
    if by == "order":
        k = muts.str.count(":") + 1
        return pd.cut(k, [0, 1, 2, 5, 10 ** 6], labels=["1", "2", "3-5", "6+"]).astype(str)
    if by == "length":
        return pd.Series([length_bucket(seq_len)] * len(df), index=df.index)
    if by == "position":
        pos = muts.str.extract(r"^[A-Z](\d+)", expand=False).astype(float)
        frac = (pos / max(1, seq_len)).clip(0, 1)
        return pd.cut(frac, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["N", "mid", "C"]).astype(str)
    raise ValueError(f"unknown bucket {by}")


def build_map(scored: dict[str, pd.DataFrame], seq_lens: dict[str, int], by: str = "order"):
    """Per-bucket cells: pooled rho, per-assay median rho, optional CI."""
    frames = []
    for assay_id, df in scored.items():
        b = _vector_buckets(df.assign(seq_len=seq_lens[assay_id]), seq_lens[assay_id], by)
        for scorer in [c for c in df.columns if c.startswith("score_")]:
            frames.append(pd.DataFrame({
                "assay": assay_id, "bucket": b.values,
                "scorer": scorer.replace("score_", ""),
                "dms": df["DMS_score"].to_numpy(dtype=float),
                "pred": df[scorer].to_numpy(dtype=float),
            }))
    if not frames:
        return []
    long = pd.concat(frames, ignore_index=True).dropna(subset=["dms", "pred"])

    cells = []
    for (bucket, scorer), g in long.groupby(["bucket", "scorer"], observed=True):
        pooled, lo, hi = spearman_with_ci(g["pred"], g["dms"])
        per_assay = []
        for _, ag in g.groupby("assay"):
            if len(ag) < 10:
                continue
            rho_a, _, _ = spearman_with_ci(ag["pred"], ag["dms"], n_boot=1, min_n=10)
            if np.isfinite(rho_a):
                per_assay.append(float(rho_a))
        median_rho = float(np.median(per_assay)) if per_assay else float("nan")
        cells.append({
            "bucket": str(bucket), "scorer": scorer, "n": int(len(g)),
            "n_assays": len(per_assay),
            "rho": round(pooled, 4) if np.isfinite(pooled) else None,
            "ci": [round(lo, 4), round(hi, 4)] if np.isfinite(lo) else None,
            "rho_median_assay": round(median_rho, 4) if np.isfinite(median_rho) else None,
            "insufficient": len(g) < MIN_N,
        })
    return cells


def route(cells: list[dict], min_rho: float = MIN_RHO) -> dict:
    """Pick the best scorer per bucket; abstain when even the best is below min_rho."""
    def score_of(c):
        v = c.get("rho_median_assay")
        return v if v is not None else c["rho"]

    best: dict[str, dict] = {}
    for c in cells:
        if c["insufficient"] or score_of(c) is None:
            continue
        cur = best.get(c["bucket"])
        if cur is None or score_of(c) > score_of(cur):
            best[c["bucket"]] = c

    decisions = {}
    for bucket, c in best.items():
        s = score_of(c)
        decisions[bucket] = ("abstain" if s < min_rho else c["scorer"], s, c["n"])
    return {"min_rho": min_rho, "decisions": decisions}


def evaluate_routing(scored: dict[str, dict[str, pd.DataFrame]], seq_lens: dict[str, int],
                     decisions: dict, by: str = "order", top_frac: float = 0.1) -> dict:
    """Compare routed selection against fixed-scorer baselines using risk-coverage.

    scored: {"esm": {assay: df}, "small": {assay: df}}
    """
    scorers = sorted(scored)
    if len(scorers) != 2:
        raise ValueError("risk-coverage routing needs exactly two scorers")
    a, b = scorers
    common = sorted(set(scored[a]) & set(scored[b]))

    per_assay = []
    skipped = 0
    for assay_id in common:
        da = scored[a][assay_id].dropna(subset=["DMS_score", "score_" + a])
        db = scored[b][assay_id].dropna(subset=["DMS_score", "score_" + b])
        m = da.merge(db[["mutant", "score_" + b]], on="mutant")
        if len(m) < MIN_MUTANTS_FOR_AURC:
            skipped += 1
            continue
        seq_len = seq_lens[assay_id]
        bucket = _vector_buckets(m, seq_len, by)

        row = {"assay": assay_id, "n": len(m)}
        for name in (a, b):
            _, _, aurc = risk_coverage_from_scores(m["score_" + name], m["DMS_score"], top_frac)
            row[f"aurc_{name}"] = round(aurc, 4)

        # routed: keep only mutants whose bucket maps to a scorer
        keep = np.zeros(len(m), dtype=bool)
        picked = np.full(len(m), np.nan)
        for i, bk in enumerate(bucket.values):
            dec = decisions.get(bk, ("abstain", 0.0, 0))[0]
            if dec in (a, b):
                keep[i] = True
                picked[i] = m["score_" + dec].iloc[i]
        row["coverage_routed"] = round(float(keep.mean()), 4)
        if keep.sum() >= MIN_MUTANTS_FOR_AURC:
            _, _, aurc_r = risk_coverage_from_scores(picked[keep], m["DMS_score"].to_numpy()[keep], top_frac)
            row["aurc_routed"] = round(aurc_r, 4)
        else:
            row["aurc_routed"] = None
        per_assay.append(row)

    def mean_of(key):
        vals = [r[key] for r in per_assay if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "top_frac": top_frac,
        "scorers": scorers,
        "assays": len(per_assay),
        "skipped": skipped,
        "summary": {
            f"always_{a}": {"aurc": mean_of(f"aurc_{a}")},
            f"always_{b}": {"aurc": mean_of(f"aurc_{b}")},
            "routed": {"aurc": mean_of("aurc_routed"),
                       "coverage": round(float(np.mean([r["coverage_routed"] for r in per_assay])), 4)
                       if per_assay else None},
            "random": {"aurc": round(1.0 - top_frac, 4)},
        },
        "per_assay": per_assay,
    }
