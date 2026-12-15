"""Per-assay reliability: rank correlation, magnitude correlation, top-k hit rate.

Usage:
  python scripts/assay_stats.py --scored reports/scored_all --out reports/assay_stats.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def stats_for(df: pd.DataFrame, top_frac: float = 0.1) -> dict:
    df = df.dropna(subset=["DMS_score", "score_esm"])
    n = len(df)
    if n < 50:
        return {"n": n, "rho_rank": None, "rho_mag": None, "top_precision": None}
    rho_rank = stats.spearmanr(df["score_esm"], df["DMS_score"]).correlation
    rho_mag = stats.spearmanr(df["score_esm"].abs(), df["DMS_score"].abs()).correlation
    k = max(10, int(n * top_frac))
    true_top = set(df.nlargest(k, "DMS_score")["mutant"])
    pred_top = set(df.nlargest(k, "score_esm")["mutant"])
    return {
        "n": n,
        "rho_rank": round(float(rho_rank), 4),
        "rho_mag": round(float(rho_mag), 4),
        "top_precision": round(len(true_top & pred_top) / k, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default="reports/scored_all")
    ap.add_argument("--out", default="reports/assay_stats.json")
    ap.add_argument("--md", default="reports/assay_stats.md")
    args = ap.parse_args()

    rows = []
    for f in sorted(Path(args.scored).glob("*.csv")):
        s = stats_for(pd.read_csv(f))
        if s["rho_rank"] is None:
            continue
        rows.append({"assay": f.stem, **s})
    df = pd.DataFrame(rows).sort_values("rho_rank")
    Path(args.out).write_text(df.to_json(orient="records", indent=1), encoding="utf-8")

    lines = ["| 测定 | n | rho_rank | rho_mag | top10 命中 |", "|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['assay'][:40]} | {r['n']:,} | {r['rho_rank']} | "
                     f"{r['rho_mag']} | {r['top_precision']} |")
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"assays: {len(df)}")
    print(f"rho_rank   median={df['rho_rank'].median():.3f}  "
          f"min={df['rho_rank'].min():.3f}  max={df['rho_rank'].max():.3f}")
    print(f"top10 hit  median={df['top_precision'].median():.3f} "
          f"(random=0.100)")
    print(f"negative rho_mag: {int((df['rho_mag'] < 0).sum())}/{len(df)}")


if __name__ == "__main__":
    main()
