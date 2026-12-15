"""Bucketing by properties a user knows before running any model."""
from __future__ import annotations

import re

MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
LENGTH_EDGES = (200, 400, 700)


def parse_mutant(mutant: str) -> list[tuple[str, int, str]] | None:
    """Parse "A123G" or "A123G:B45C" into [(wt, pos, mt), ...]. None if malformed."""
    out = []
    for part in str(mutant).split(":"):
        m = MUT_RE.match(part.strip())
        if not m:
            return None
        out.append((m.group(1), int(m.group(2)), m.group(3)))
    return out


def order_bucket(mutant: str) -> str:
    """1 / 2 / 3-5 / 6+ mutation sites."""
    parts = [p for p in str(mutant).split(":") if p.strip()]
    k = len(parts)
    if k <= 1:
        return "1"
    if k == 2:
        return "2"
    if k <= 5:
        return "3-5"
    return "6+"


def length_bucket(seq_len: int) -> str:
    if seq_len <= LENGTH_EDGES[0]:
        return "S"
    if seq_len <= LENGTH_EDGES[1]:
        return "M"
    if seq_len <= LENGTH_EDGES[2]:
        return "L"
    return "XL"


def position_bucket(mutant: str, seq_len: int) -> str:
    """Where the first mutated site sits along the chain."""
    parsed = parse_mutant(mutant)
    if not parsed or seq_len <= 0:
        return "unknown"
    pos = min(p for _, p, _ in parsed)
    frac = pos / seq_len
    if frac <= 1 / 3:
        return "N"
    if frac >= 2 / 3:
        return "C"
    return "mid"


def bucket_of(seq_len: int, mutant: str) -> dict[str, str]:
    return {
        "length": length_bucket(seq_len),
        "order": order_bucket(mutant),
        "position": position_bucket(mutant, seq_len),
    }
