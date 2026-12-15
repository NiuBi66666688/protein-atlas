import numpy as np

from proteinatlas.scorers import ESMMaskedMarginal


class Fake(ESMMaskedMarginal):
    def __init__(self, table):
        self.cache = {}
        self.batch = 4
        self.device = "cpu"
        self._table = table

    def _need(self, seq, positions):
        self.cache[seq] = {p: v for p, v in self._table.items() if p in set(positions)}


def test_stats_count_reasons():
    s = Fake({1: {"A": 0.0, "G": -1.0}})
    scores, st = s.score_with_stats("AAA", ["A1G", "XX1G", "A9G", "C1G"])
    assert np.isclose(scores[0], -1.0)
    assert st["unparseable"] == 1
    assert st["out_of_range"] == 1
    assert st["wt_mismatch"] == 1


def test_truncated_flag():
    s = Fake({1: {"A": 0.0, "G": -1.0}})
    _, st = s.score_with_stats("A" * 50, ["A1G"])
    assert st["truncated"] is False
    _, st2 = s.score_with_stats("A" * 2000, ["A1G"])
    assert st2["truncated"] is True
