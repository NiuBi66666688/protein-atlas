"""Render reports/map.json into a markdown table and a PNG heatmap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def render_table(cells, model: str) -> str:
    rows = [c for c in cells if c["scorer"] == model]
    rows.sort(key=lambda c: c["bucket"])
    lines = ["| 阶数桶 | 突变数 | 测定数 | 池化 rho | 每测定中位数 | 95% CI |",
             "|---|---|---|---|---|---|"]
    for c in rows:
        ci = f"[{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]" if c.get("ci") else "n/a"
        med = c.get("rho_median_assay")
        lines.append(f"| {c['bucket']} | {c['n']:,} | {c['n_assays']} | "
                     f"{c['rho']} | {med if med is not None else 'n/a'} | {ci} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="reports/map.json")
    ap.add_argument("--model", default="esm")
    ap.add_argument("--out-md", default="reports/map.md")
    ap.add_argument("--out-png", default="reports/map.png")
    args = ap.parse_args()

    payload = json.loads(Path(args.map).read_text(encoding="utf-8"))
    cells = payload["cells"]
    table = render_table(cells, args.model)
    Path(args.out_md).write_text("# 可靠性地图\n\n" + table + "\n", encoding="utf-8")
    print(table)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib unavailable, skipped png")
        return

    rows = [c for c in cells if c["scorer"] == args.model]
    buckets = [c["bucket"] for c in rows]
    vals = [c["rho"] for c in rows]
    fig, ax = plt.subplots(figsize=(6, 2.6), dpi=150)
    ax.bar(buckets, vals, color="#3d7ab8")
    ax.set_ylabel("pooled Spearman")
    ax.set_xlabel("mutation order")
    ax.axhline(0.2, color="#c0392b", linestyle="--", linewidth=1)
    ax.text(0.02, 0.22, "abstain threshold", color="#c0392b", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out_png)
    print(f"wrote {args.out_png}")


if __name__ == "__main__":
    main()
