"""Command line entry points: fetch / map / route / score / demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .buckets import bucket_of
from .metrics import risk_coverage, spearman_with_ci
from .router import build_map, route


def _write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_fetch(args) -> int:
    assays = data.load_assays(args.spec)
    ref = data.load_reference(args.cache)
    missing = 0
    for a in assays:
        try:
            data.fetch_assay(a["id"], args.cache)
        except data.DataUnavailable as exc:           # no cache and no network
            print(f"[warn] {a['id']}: {exc}", file=sys.stderr)
            missing += 1
    print(f"fetched {len(assays) - missing}/{len(assays)} assays into {args.cache}")
    print(f"reference rows: {len(ref)}")
    if missing == len(assays):
        return 4
    return 0 if missing == 0 else 3


def cmd_map(args) -> int:
    from .scorers import ESMMaskedMarginal

    assays = data.load_assays(args.spec)
    ref = data.load_reference(args.cache)
    seq_by_id = {}
    for a in assays:
        row = ref[ref["DMS_id"].astype(str).str.startswith(a["id"][:24])]
        if len(row) == 0:
            print(f"[warn] no sequence for {a['id']}", file=sys.stderr)
            continue
        seq_by_id[a["id"]] = str(row.iloc[0]["target_seq"])

    scorer = ESMMaskedMarginal(args.model_dir, device=args.device)
    scored_dir = Path(args.scored_dir)
    scored_dir.mkdir(parents=True, exist_ok=True)
    scored, seq_lens, diag = {}, {}, {}
    for assay_id, seq in seq_by_id.items():
        cached = scored_dir / f"{assay_id}.csv"
        if cached.exists() and cached.stat().st_size > 1000:
            scored[assay_id] = pd.read_csv(cached)
            seq_lens[assay_id] = len(seq)
            print(f"{assay_id:45s} cached n={len(scored[assay_id])}", flush=True)
            continue
        csv_path = Path(args.cache) / f"{assay_id}.csv"
        if not csv_path.exists():
            print(f"[warn] {assay_id}: csv missing, skipped", file=sys.stderr)
            continue
        df = data.load_assay(csv_path)
        if hasattr(scorer, "score_with_stats"):
            scores, st = scorer.score_with_stats(seq, df["mutant"].tolist())
        else:
            scores, st = scorer.score(seq, df["mutant"].tolist()), {}
        diag[assay_id] = st
        keep = np.isfinite(scores)
        df = df.loc[keep].assign(score_esm=scores[keep])
        if len(df) == 0:
            print(f"[warn] {assay_id}: no scorable mutants", file=sys.stderr)
            continue
        scored[assay_id] = df
        seq_lens[assay_id] = len(seq)
        df.to_csv(cached, index=False)
        print(f"{assay_id:45s} n={len(df):6d} len={len(seq):5d}", flush=True)

    cells = build_map(scored, seq_lens)
    totals = {}
    for st in diag.values():
        for k, v in st.items():
            totals[k] = totals.get(k, 0) + v
    _write_json(args.out, {"model": args.model_name, "by": "order",
                           "n_assays": len(scored), "cells": cells,
                           "diagnostics": totals, "per_assay": diag})
    print(f"wrote {args.out} ({len(cells)} cells)")
    return 0


def cmd_route(args) -> int:
    from .router import evaluate_routing

    payload = json.loads(Path(args.map).read_text(encoding="utf-8"))
    decision = route(payload["cells"], min_rho=args.min_rho)
    for bucket, (scorer, rho, n) in sorted(decision["decisions"].items()):
        print(f"{bucket:>8} -> {scorer:<8} rho={rho:.3f} n={n}")

    if args.scored:
        names = args.scorer_names.split(",") if args.scorer_names else [f"s{i}" for i in range(len(args.scored))]
        scored, lens = {}, {}
        for name, d in zip(names, args.scored):
            table = {}
            for f in Path(d).glob("*.csv"):
                df = pd.read_csv(f)
                cols = [c for c in df.columns if c.startswith("score_")]
                if cols and f"score_{name}" not in df.columns:
                    df = df.rename(columns={cols[0]: f"score_{name}"})
                table[f.stem] = df
            scored[name] = table
        ref = Path(args.reference)
        if ref.exists():
            meta = pd.read_csv(ref)
            lens = {str(r["DMS_id"]): int(r["seq_len"]) for _, r in meta.iterrows()}
        report = evaluate_routing(scored, lens, decision["decisions"], top_frac=args.top_frac)
        decision["risk_coverage"] = report["summary"]
        decision["per_assay"] = report["per_assay"]
        print()
        for k, v in report["summary"].items():
            print(f"{k:>16}: aurc={v['aurc']}  coverage={v.get('coverage','-')}")

    _write_json(args.out, decision)
    print(f"\nwrote {args.out}")
    return 0


def cmd_score(args) -> int:
    from .scorers import ESMMaskedMarginal

    seq = Path(args.seq_file).read_text(encoding="utf-8").splitlines()
    seq = "".join(l.strip() for l in seq if not l.startswith(">"))
    mutants = [m.strip() for m in Path(args.mutants).read_text(encoding="utf-8").splitlines() if m.strip()]
    scorer = ESMMaskedMarginal(args.model_dir, device=args.device)
    scores = scorer.score(seq, mutants)
    b = bucket_of(len(seq), mutants[0]) if mutants else {}
    print(json.dumps({"n": int(np.isfinite(scores).sum()), "bucket": b,
                      "top": sorted(zip(mutants, scores.tolist()), key=lambda t: -t[1])[:5]},
                     ensure_ascii=False, indent=1))
    return 0


def cmd_demo(args) -> int:
    root = Path(__file__).resolve().parents[2] / "data" / "demo"
    meta = json.loads((root / "demo_meta.json").read_text(encoding="utf-8"))
    assay = pd.read_csv(root / "demo_assay.csv")
    scores = pd.read_csv(root / "demo_scores.csv")
    df = assay.merge(scores, on="mutant")
    df["bucket"] = pd.cut(df["mutant"].astype(str).str.count(":").add(1),
                          [0, 1, 2, 5, 10 ** 6], labels=["1", "2", "3-5", "6+"]).astype(str)

    cells = []
    for bucket, g in df.groupby("bucket"):
        rho, lo, hi = spearman_with_ci(g["score_esm"], g["DMS_score"])
        cells.append({"bucket": bucket, "scorer": "esm", "n": int(len(g)),
                      "n_assays": 1,
                      "rho": round(rho, 4) if np.isfinite(rho) else None,
                      "ci": [round(lo, 4), round(hi, 4)] if np.isfinite(lo) else None,
                      "rho_median_assay": round(rho, 4) if np.isfinite(rho) else None,
                      "insufficient": len(g) < 30})
    decision = route(cells)

    print(f"assay: {meta['assay']}  seq_len: {meta['seq_len']}  model: {meta['model']}")
    print("bucket     n     rho      95% CI")
    for c in sorted(cells, key=lambda c: c["bucket"]):
        ci = f"[{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]" if c["ci"] else "n/a"
        print(f"{c['bucket']:>6}  {c['n']:>4}  {str(c['rho']):>6}  {ci}")
    print()
    for bucket, (scorer, rho, n) in sorted(decision["decisions"].items()):
        print(f"{bucket:>6} -> {scorer} (rho={rho:.3f}, n={n})")
    return 0


def cmd_describe(args) -> int:
    """Report what the model gives on a set of assays, one row each."""
    from scipy import stats

    rows = []
    for f in sorted(Path(args.scored).glob("*.csv")):
        df = pd.read_csv(f).dropna(subset=["DMS_score", "score_esm"])
        if len(df) < args.min_n:
            continue
        rho = stats.spearmanr(df["score_esm"], df["DMS_score"]).correlation
        k = max(10, int(len(df) * args.top_frac))
        hit = len(set(df.nlargest(k, "DMS_score")["mutant"]) & set(df.nlargest(k, "score_esm")["mutant"])) / k
        rows.append({"assay": f.stem, "n": len(df),
                     "rho_rank": round(float(rho), 4), "top_precision": round(hit, 4)})
    if not rows:
        print("no scored assays found", file=sys.stderr)
        return 3
    out = pd.DataFrame(rows).sort_values("rho_rank")
    print(out.to_string(index=False))
    print()
    print(f"assays={len(out)}  rho_median={out['rho_rank'].median():.3f}  "
          f"top{int(args.top_frac*100)}_median={out['top_precision'].median():.3f} "
          f"(random={args.top_frac:.2f})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out.to_json(orient="records", indent=1), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="proteinatlas")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch", help="download assays")
    p.add_argument("--spec", required=True)
    p.add_argument("--cache", required=True)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("map", help="score assays and build the reliability map")
    p.add_argument("--spec", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--model-name", default="esm2-650m")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="reports/map.json")
    p.add_argument("--scored-dir", default="reports/scored")
    p.set_defaults(func=cmd_map)

    p = sub.add_parser("route", help="turn a map into decisions")
    p.add_argument("--map", required=True)
    p.add_argument("--min-rho", type=float, default=0.2)
    p.add_argument("--out", default="reports/route.json")
    p.add_argument("--scored", action="append", default=[],
                   help="scored dirs, two of them for risk-coverage routing")
    p.add_argument("--scorer-names", default="", help="comma separated, e.g. esm,small")
    p.add_argument("--reference", default="data/cache/ProteinGym_reference_file_substitutions.csv")
    p.add_argument("--top-frac", type=float, default=0.1)
    p.set_defaults(func=cmd_route)

    p = sub.add_parser("score", help="score mutants for one sequence")
    p.add_argument("--seq-file", required=True)
    p.add_argument("--mutants", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("describe", help="per-assay reliability report")
    p.add_argument("--scored", required=True)
    p.add_argument("--min-n", type=int, default=50)
    p.add_argument("--top-frac", type=float, default=0.1)
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("demo", help="offline demo on bundled data")
    p.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())