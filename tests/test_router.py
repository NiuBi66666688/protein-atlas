from proteinatlas.router import MIN_RHO, route


def test_route_picks_best_and_abstains():
    cells = [
        {"bucket": "1", "scorer": "esm", "n": 100, "rho": 0.6, "ci": None, "insufficient": False},
        {"bucket": "1", "scorer": "small", "n": 100, "rho": 0.3, "ci": None, "insufficient": False},
        {"bucket": "6+", "scorer": "esm", "n": 100, "rho": 0.05, "ci": None, "insufficient": False},
        {"bucket": "6+", "scorer": "small", "n": 100, "rho": 0.02, "ci": None, "insufficient": False},
    ]
    d = route(cells, min_rho=MIN_RHO)["decisions"]
    assert d["1"][0] == "esm"
    assert d["6+"][0] == "abstain"


def test_route_ignores_insufficient():
    cells = [{"bucket": "1", "scorer": "esm", "n": 5, "rho": 0.9, "ci": None, "insufficient": True}]
    assert route(cells)["decisions"] == {}
