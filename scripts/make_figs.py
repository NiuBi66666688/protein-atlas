"""Two figures: rho distribution across assays, and bucket medians."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    desc = json.loads((root / "reports" / "describe_all.json").read_text(encoding="utf-8"))
    rho = sorted(x["rho_rank"] for x in desc)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), dpi=150)

    axes[0].hist(rho, bins=18, color="#3d7ab8", edgecolor="white")
    axes[0].axvline(0.2, color="#c0392b", linestyle="--", linewidth=1)
    axes[0].axvline(0.0, color="#888", linewidth=0.8)
    axes[0].set_xlabel("Spearman (per assay)")
    axes[0].set_ylabel("assays")
    axes[0].set_title(f"84 assays: {sum(1 for r in rho if r < 0.2)} below 0.2")

    cells = json.loads((root / "reports" / "map_all.json").read_text(encoding="utf-8"))["cells"]
    cells = sorted(cells, key=lambda c: c["bucket"])
    labels = [f"{c['bucket']}\n(n={c['n_assays']})" for c in cells]
    vals = [c["rho_median_assay"] for c in cells]
    axes[1].bar(labels, vals, color="#e05252")
    axes[1].set_ylim(0, 0.6)
    axes[1].set_ylabel("median Spearman")
    axes[1].set_title("by mutation order")
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)

    fig.tight_layout()
    out = root / "reports" / "summary.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
