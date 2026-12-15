import pandas as pd

from proteinatlas.router import build_map


def _fake():
    rows = []
    for i in range(200):
        rows.append({"mutant": f"A{i+1}G", "DMS_score": float(i % 7),
                     "score_esm": float(i % 5)})
    return pd.DataFrame(rows)


def test_build_map_is_deterministic():
    scored = {"x": _fake()}
    lens = {"x": 300}
    a = build_map(scored, lens)
    b = build_map(scored, lens)
    assert a == b
    assert len(a) >= 1
