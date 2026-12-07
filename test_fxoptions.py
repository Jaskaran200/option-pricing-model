import numpy as np
from fxoptions import *

ARGS = (7.0, 7.1, 0.5, 0.02, 0.05, 0.06)

def test_put_call_parity():
    S, K, T, r, q, _ = ARGS
    diff = garman_kohlhagen(*ARGS) - garman_kohlhagen(*ARGS, kind="put")
    assert np.isclose(diff, S * np.exp(-q * T) - K * np.exp(-r * T))

def test_tree_and_monte_carlo_match_closed_form():
    exact = garman_kohlhagen(*ARGS)
    assert abs(crr_tree(*ARGS, N=1000) - exact) < 1e-4
    price, se = monte_carlo(*ARGS, method="control")
    assert abs(price - exact) < 4 * se

def test_greeks_match_finite_differences():
    S, K, T, r, q, v = ARGS
    f, h = garman_kohlhagen, 1e-4
    for kind in ("call", "put"):
        g = greeks(*ARGS, kind=kind)
        assert np.isclose(g["delta"], (f(S+h,K,T,r,q,v,kind) - f(S-h,K,T,r,q,v,kind)) / (2*h), rtol=1e-5)
        assert np.isclose(g["gamma"], (f(S+h,K,T,r,q,v,kind) - 2*f(S,K,T,r,q,v,kind) + f(S-h,K,T,r,q,v,kind)) / h**2, rtol=1e-3)
        assert np.isclose(g["vega"], (f(S,K,T,r,q,v+h,kind) - f(S,K,T,r,q,v-h,kind)) / (2*h), rtol=1e-5)
        assert np.isclose(g["theta"], -(f(S,K,T+h,r,q,v,kind) - f(S,K,T-h,r,q,v,kind)) / (2*h), rtol=1e-5)
        assert np.isclose(g["rho"], (f(S,K,T,r+h,q,v,kind) - f(S,K,T,r-h,q,v,kind)) / (2*h), rtol=1e-5)

def test_american_not_below_european():
    for kind in ("call", "put"):
        assert crr_tree(*ARGS, kind=kind, american=True) >= crr_tree(*ARGS, kind=kind)

def test_hedging_error_falls_with_frequency():
    rng = np.random.default_rng(0)
    steps = (0.02 - 0.05 - 0.5 * 0.05**2) / DAYS + 0.05 / np.sqrt(DAYS) * rng.standard_normal((500, 21))
    paths = 7 * np.exp(np.hstack([np.zeros((500, 1)), steps.cumsum(axis=1)]))
    std = {n: np.std([delta_hedge_pnl(p, 0.05, 0.02, 0.05, every=n) for p in paths]) for n in (1, 5)}
    assert std[1] < 0.7 * std[5]
