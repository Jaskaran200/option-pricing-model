"""FX option pricing, Greeks, volatility models and backtests."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, t as student_t, chi2

DAYS = 252

# ---------- data ----------
def load_data(path="USDCNY.csv", window=5, max_gap=0.0075):
    """Load closes and drop bad prints.

    A print is dropped if it is more than max_gap (in log terms) away from the
    median of the surrounding `window` closes. Spikes that reverse are removed,
    while moves that persist are kept.
    """
    close = pd.read_csv(path, skiprows=3, header=None, index_col=0, parse_dates=True)[1].dropna()
    median = close.rolling(window, center=True, min_periods=1).median()
    bad = np.abs(np.log(close / median)) > max_gap
    return close[~bad], list(close.index[bad])

# ---------- pricing (r = domestic rate, q = foreign rate) ----------
def _d1d2(S, K, T, r, q, sigma):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)

def garman_kohlhagen(S, K, T, r, q, sigma, kind="call"):
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    w = 1 if kind == "call" else -1
    return w * (S * np.exp(-q * T) * norm.cdf(w * d1) - K * np.exp(-r * T) * norm.cdf(w * d2))

def greeks(S, K, T, r, q, sigma, kind="call"):
    """Delta, gamma, vega, theta (per year), domestic rho."""
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    w = 1 if kind == "call" else -1
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    return {
        "delta": w * dq * norm.cdf(w * d1),
        "gamma": dq * norm.pdf(d1) / (S * sigma * np.sqrt(T)),
        "vega": S * dq * norm.pdf(d1) * np.sqrt(T),
        "theta": (-S * dq * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                  + w * q * S * dq * norm.cdf(w * d1) - w * r * K * dr * norm.cdf(w * d2)),
        "rho": w * K * T * dr * norm.cdf(w * d2),
    }

def crr_tree(S, K, T, r, q, sigma, N=500, kind="call", american=False):
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    w = 1 if kind == "call" else -1
    j = np.arange(N + 1)
    value = np.maximum(w * (S * u**j * d**(N - j) - K), 0)
    for i in range(N - 1, -1, -1):
        value = np.exp(-r * dt) * (p * value[1:] + (1 - p) * value[:-1])
        if american:
            j = np.arange(i + 1)
            value = np.maximum(value, w * (S * u**j * d**(i - j) - K))
    return value[0]

def monte_carlo(S, K, T, r, q, sigma, n=100_000, kind="call", method="plain", seed=42):
    """Return (price, standard error). method: plain, antithetic or control."""
    rng = np.random.default_rng(seed)
    w = 1 if kind == "call" else -1
    z = rng.standard_normal(n // 2 if method == "antithetic" else n)
    def terminal(z):
        return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    def payoff(ST):
        return np.exp(-r * T) * np.maximum(w * (ST - K), 0)
    ST = terminal(z)
    x = payoff(ST)
    if method == "antithetic":
        x = 0.5 * (x + payoff(terminal(-z)))
    elif method == "control":   # discounted spot has a known mean
        c = np.exp(-r * T) * ST
        beta = np.cov(x, c)[0, 1] / np.var(c, ddof=1)
        x = x - beta * (c - S * np.exp(-q * T))
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))

# ---------- volatility (every forecast uses past returns only) ----------
def rolling_variance(ret, window=63):
    return (ret**2).rolling(window).mean().shift(1)

def ewma_variance(ret, lam=0.94):
    return (ret**2).ewm(alpha=1 - lam, adjust=False).mean().shift(1)

def garch_variance(ret, params):
    omega, alpha, beta = params[:3]
    x = np.asarray(ret)
    v = np.empty(len(x))
    v[0] = omega / (1 - alpha - beta)
    for i in range(1, len(x)):
        v[i] = omega + alpha * x[i - 1]**2 + beta * v[i - 1]
    return pd.Series(v, index=ret.index)

def fit_garch(ret, dist="normal"):
    """Maximum-likelihood GARCH(1,1) with zero mean; dist is 'normal' or 't'."""
    scale = ret.std()
    x = ret / scale                      # rescale for stable optimisation
    def nll(p):
        omega, alpha, beta = p[:3]
        if alpha + beta >= 0.999:
            return 1e10
        v = garch_variance(x, p).to_numpy()
        if dist == "normal":
            return -norm.logpdf(x, scale=np.sqrt(v)).sum()
        nu = p[3]
        s = np.sqrt(v * (nu - 2) / nu)
        return -student_t.logpdf(x, nu, scale=s).sum()
    bounds = [(1e-6, 1), (1e-6, 0.5), (0, 0.998)] + ([(2.1, 50)] if dist == "t" else [])
    fits = []
    for omega, alpha, beta in [(0.05, 0.08, 0.90), (0.2, 0.15, 0.60), (0.5, 0.2, 0.2)]:
        start = [omega, alpha, beta] + ([6.0] if dist == "t" else [])
        fits.append(minimize(nll, start, bounds=bounds, method="L-BFGS-B"))
    res = min((f for f in fits if f.success), key=lambda f: f.fun)
    p = res.x.copy()
    p[0] *= scale**2
    return p

def garch_average_variance(next_var, params, horizon):
    """Average daily variance forecast over the next `horizon` days."""
    omega, alpha, beta = params[:3]
    phi = alpha + beta
    long_run = omega / (1 - phi)
    return long_run + (next_var - long_run) * (1 - phi**horizon) / (horizon * (1 - phi))

def qlike(realised_sq, forecast_var):
    """QLIKE loss (lower is better); robust to noisy variance proxies."""
    return float(np.mean(np.log(forecast_var) + realised_sq / forecast_var))

# ---------- risk ----------
def kupiec_test(breaches, n, level):
    """Likelihood-ratio test that the breach frequency equals 1 - level."""
    p, ph = 1 - level, breaches / n
    def ll(prob):
        a = breaches * np.log(prob) if breaches else 0.0
        b = (n - breaches) * np.log(1 - prob) if n > breaches else 0.0
        return a + b
    return float(chi2.sf(-2 * (ll(p) - ll(ph)), 1))

# ---------- delta hedging ----------
def delta_hedge_pnl(path, sigma, r, q, every=1, cost=0.0):
    """P&L of selling one ATM call on path[0] and delta hedging to expiry.

    path: daily spots over the option life; cost: proportional cost per FX trade.
    """
    n = len(path) - 1
    dt = 1 / DAYS
    S0 = K = path[0]
    cash = garman_kohlhagen(S0, K, n * dt, r, q, sigma)
    held = 0.0                                     # units of foreign currency
    for i in range(n):
        if i % every == 0:
            target = greeks(path[i], K, (n - i) * dt, r, q, sigma)["delta"]
            trade = target - held
            cash -= trade * path[i] + cost * abs(trade) * path[i]
            held = target
        cash *= np.exp(r * dt)
        held *= np.exp(q * dt)                     # foreign interest accrues
    cash += held * path[-1] - cost * abs(held) * path[-1]
    return cash - max(path[-1] - K, 0)
