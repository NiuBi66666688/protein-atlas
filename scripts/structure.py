"""Structural context: does ESM do worse at buried sites?

Burial proxy = number of CA atoms within 8 A (contact number). Cheap, robust,
and does not need an SASA library. AlphaFold models use UniProt numbering, which
matches the ProteinGym target sequences.
"""
from __future__ import annotations

import glob
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CACHE = Path("structures")
AF = "https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v4.pdb"
CONTACT_CUTOFF = 8.0


def opener():
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    h = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
    return urllib.request.build_opener(*h)


def fetch(uid: str) -> Path | None:
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"{uid}.pdb"
    if p.exists() and p.stat().st_size > 1000:
        return p
    try:
        req = urllib.request.Request(AF.format(uid=uid), headers={"User-Agent": "proteinatlas/0.1"})
        with opener().open(req, timeout=60) as r:
            p.write_bytes(r.read())
        return p
    except Exception as exc:
        print(f"[warn] {uid}: {exc}")
        return None


def ca_coords(path: Path):
    """Return (residue_number, xyz) for CA atoms."""
    nums, xyz = [], []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            nums.append(int(line[22:26]))
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(nums), np.array(xyz)


def contacts(xyz: np.ndarray, cutoff: float = CONTACT_CUTOFF) -> np.ndarray:
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    return (d < cutoff).sum(axis=1) - 1


def main():
    ref = pd.read_csv("data/cache/ProteinGym_reference_file_substitutions.csv")
    uid = {str(r["DMS_id"]): str(r["UniProt_ID"]) for _, r in ref.iterrows()}
    scored = {Path(f).stem: pd.read_csv(f) for f in glob.glob("reports/scored_all/*.csv")}

    rows = []
    got = 0
    for assay, df in scored.items():
        uniprot = uid.get(assay)
        if not uniprot:
            continue
        path = fetch(uniprot)
        if path is None:
            continue
        nums, xyz = ca_coords(path)
        if len(nums) < 20:
            continue
        got += 1
        cn = contacts(xyz)
        pos2cn = {int(n): float(c) for n, c in zip(nums, cn)}

        def mut_pos(m):
            s = str(m).split(":")[0]
            try:
                return int(s[1:-1])
            except Exception:
                return None

        df = df.assign(pos=[mut_pos(m) for m in df["mutant"]])
        df = df[df["pos"].notna()]
        df = df.assign(cn=[pos2cn.get(int(p), np.nan) for p in df["pos"]]).dropna(subset=["cn"])
        if len(df) < 100:
            continue
        for label, mask in [("buried", df["cn"] >= 12), ("medium", (df["cn"] >= 8) & (df["cn"] < 12)),
                            ("exposed", df["cn"] < 8)]:
            g = df[mask]
            if len(g) < 50:
                continue
            rho = stats.spearmanr(g["score_esm"], g["DMS_score"]).correlation
            rows.append({"assay": assay, "uniprot": uniprot, "burial": label,
                         "n": len(g), "rho": round(float(rho), 4)})

    t = pd.DataFrame(rows)
    t.to_json("reports/structure.json", orient="records", indent=1)
    print(f"structures: {got}/{len(scored)}")
    print()
    summary = t.groupby("burial").agg(assays=("assay", "nunique"),
                                      mutants=("n", "sum"),
                                      rho_median=("rho", "median")).round(3)
    print(summary.to_string())
    print()
    for label in ["buried", "medium", "exposed"]:
        s = t[t.burial == label]["rho"]
        if len(s):
            print(f"{label:>8}: n={len(s):>3} median={s.median():.3f} p25={s.quantile(.25):.3f} p75={s.quantile(.75):.3f}")


if __name__ == "__main__":
    main()
