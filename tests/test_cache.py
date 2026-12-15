import numpy as np

from proteinatlas.scorers import ESMMaskedMarginal


class FakeScorer(ESMMaskedMarginal):
    """Bypasses torch: _need is stubbed and records how often it is called."""

    def __init__(self, table):
        self.cache = {}
        self.batch = 4
        self.device = "cpu"
        self.calls = 0
        self._table = table

    def _need(self, seq, positions):
        self.calls += 1
        self.cache[seq] = {p: v for p, v in self._table.items() if p in set(positions)}


def test_position_cache_avoids_recompute():
    table = {1: {"A": 0.0, "G": -1.0}}
    s = FakeScorer(table)
    first = s.score("AAA", ["A1G"])
    assert np.isclose(first[0], -1.0)
    second = s.score("AAA", ["A1G", "A1G"])
    assert s.calls == 1, "second call must hit the cache"
    assert np.allclose(second, [-1.0, -1.0])


def test_unknown_position_returns_nan():
    s = FakeScorer({1: {"A": 0.0, "G": -1.0}})
    out = s.score("AAA", ["A9G"])
    assert np.isnan(out[0])
