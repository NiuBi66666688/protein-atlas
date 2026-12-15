"""Loading ProteinGym metadata and per-assay tables."""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import pandas as pd

class DataUnavailable(RuntimeError):
    """Raised when a file is neither cached nor downloadable."""


HF_BASE = "https://hf-mirror.com/datasets/OATML-Markslab/ProteinGym/resolve/main"
REF_NAME = "ProteinGym_reference_file_substitutions.csv"


def _opener():
    """Honour HTTP(S)_PROXY so the same code works behind the cluster proxy."""
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") \
        or os.environ.get("http_proxy") or os.environ.get("HTTP_PROXY")
    handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
    return urllib.request.build_opener(*handlers)


def _get(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "proteinatlas/0.1"})
    try:
        with _opener().open(req, timeout=timeout) as r, open(dest, "wb") as fh:
            fh.write(r.read())
    except Exception as exc:  # network down and nothing cached
        raise DataUnavailable(f"{url}: {exc}") from exc
    return dest


def fetch_reference(cache_dir: str | Path) -> Path:
    dest = Path(cache_dir) / REF_NAME
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    return _get(f"{HF_BASE}/{REF_NAME}", dest)


def fetch_assay(assay_id: str, cache_dir: str | Path) -> Path:
    dest = Path(cache_dir) / f"{assay_id}.csv"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    return _get(f"{HF_BASE}/ProteinGym_substitutions/{assay_id}.csv", dest)


def load_reference(cache_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(fetch_reference(cache_dir))
    if "seq_len" in df.columns:
        df["seq_len"] = df["seq_len"].astype(int)
    return df


def load_assays(spec_path: str | Path) -> list[dict]:
    return json.loads(Path(spec_path).read_text(encoding="utf-8"))["assays"]


def load_assay(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"mutant", "DMS_score"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return df[["mutant", "DMS_score"]].dropna()