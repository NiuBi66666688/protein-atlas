"""Build the reliability map and route mutants to a scorer (or abstain)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .buckets import bucket_of, length_bucket
from .metrics import risk_coverage, spearman_with_ci

MIN_N = 30
MIN_RHO = 0.2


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
    """Build per-bucket reliability cells.

    Reports the pooled Spearman over all mutants and the median of per-assay
    Spearman values. Pooled is dominated by the largest assays, so routing uses
    the median.
    """
    import numpy as np

    frames = []
    for assay_id, df in scored.items():
        seq_len = seq_lens[assay_id]
        b = _vector_buckets(df, seq_len, by)
        for scorer in [c for c in df.columns if c.startswith("score_")]:
            frames.append(pd.DataFrame({
                "assay": assay_id,
                "bucket": b.values,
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
            "bucket": str(bucket),
            "scorer": scorer,
            "n": int(len(g)),
            "n_assays": len(per_assay),
            "rho": round(pooled, 4) if np.isfinite(pooled) else None,
            "ci": [round(lo, 4), round(hi, 4)] if np.isfinite(lo) else None,
            "rho_median_assay": round(median_rho, 4) if np.isfinite(median_rho) else None,
            "insufficient": len(g) < MIN_N,
        })
    return cells


def route(cells: list[dict], min_rho: float = MIN_RHO) -> dict:
    """Pick the best scorer per bucket; abstain when even the best is below min_rho."""
    best: dict[str, dict] = {}
    def score_of(c):
        v = c.get("rho_median_assay")
        return v if v is not None else c["rho"]

    for c in cells:
        if c["insufficient"] or score_of(c) is None:
            continue
        cur = best.get(c["bucket"])
        if cur is None or score_of(c) > score_of(cur):
            best[c["bucket"]] = c
    decisions = {}
    for bucket, c in best.items():
        s = c.get("rho_median_assay")
        s = s if s is not None else c["rho"]
        decisions[bucket] = ("abstain" if s < min_rho else c["scorer"], s, c["n"])
    return {"min_rho": min_rho, "decisions": decisions}


def evaluate_routing(scored: dict[str, pd.DataFrame], seq_lens: dict[str, int],
                     decisions: dict, by: str = "order") -> dict:
    """Compare routed confidence against always-using-one-scorer baselines."""
    per = []
    for assay_id, df in scored.items():
        seq_len = seq_lens[assay_id]
        for _, r in df.iterrows():
            b = bucket_of(seq_len, r["mutant"])[by]
            dec, rho, _ = decisions.get(b, ("abstain", 0.0, 0))
            for c in df.columns:
                if not c.startswith("score_"):
                    continue
                scorer = c.replace("score_", "")
                per.append({"bucket": b, "scorer": scorer, "chosen": scorer == dec,
                            "conf": float(r[c]), "pred": float(r[c]), "dms": float(r["DMS_score"])})
    long = pd.DataFrame(per)
    out = {}
    for scorer in sorted(long["scorer"].unique()):
        g = long[long["scorer"] == scorer]
        rho, lo, hi = spearman_with_ci(g["pred"], g["dms"])
        out[f"always_{scorer}"] = {"n": int(len(g)), "rho": round(rho, 4)}
    chosen = long[long["chosen"]]
    if len(chosen):
        rho, lo, hi = spearman_with_ci(chosen["pred"], chosen["dms"])
        out["routed"] = {"n": int(len(chosen)), "rho": round(rho, 4),
                         "ci": [round(lo, 4), round(hi, 4)] if np.isfinite(lo) else None}
    return out