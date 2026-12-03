"""Pairs trading: a cointegration test written from scratch, and a simulator for the classic rules.

The idea. Two assets tied together by economics (Coke and Pepsi, two indices of
the same market) can each wander without limit while the *gap* between them
keeps getting pulled back. If so, the gap is tradable: when it is unusually
wide, sell the expensive one and buy the cheap one, and wait.

"Cointegrated" is the statistical name for "the gap is pulled back". The test
used here is Engle-Granger:

  1. Regress log price A on log price B:  logA = alpha + beta * logB + gap.
     beta is the hedge ratio: how much B offsets one unit of A.
  2. Test whether the gap is mean-reverting with an ADF regression:
         change in gap  =  rho * (yesterday's gap)  +  phi * (yesterday's change)  +  noise
     If rho is clearly negative, a high gap tends to fall and a low gap tends
     to rise. The test statistic is rho divided by its standard error.

That statistic does not follow a textbook t-distribution, so instead of
copying critical values from a table, `null_distribution` simulates pairs of
unrelated random walks and records what the statistic looks like when there is
truly nothing there. A p-value is the share of those simulations that look at
least as mean-reverting as the real pair.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from .env import step_reward

# --- The pairs, fixed before any result was looked at ---------------------------
# Each has a plain economic reason to move together. (A, B, why)
PAIRS = [
    ("KO", "PEP", "soft drinks"),
    ("XOM", "CVX", "integrated oil majors"),
    ("V", "MA", "card networks"),
    ("HD", "LOW", "home improvement retail"),
    ("GS", "MS", "investment banks"),
    ("JPM", "BAC", "money-centre banks"),
    ("UPS", "FDX", "parcel delivery"),
    ("WMT", "TGT", "big-box retail"),
    ("T", "VZ", "telecoms"),
    ("CAT", "DE", "heavy machinery"),
    ("UNP", "CSX", "railroads"),
    ("MRK", "PFE", "large pharma"),
    ("PG", "CL", "household products"),
    ("GM", "F", "US automakers"),
    ("DAL", "UAL", "US airlines"),
    ("EWA", "EWC", "commodity-exporting economies (Australia, Canada)"),
    ("GLD", "GDX", "gold and gold miners"),
    ("GLD", "SLV", "precious metals"),
    ("XLE", "XOP", "energy sector and oil & gas producers"),
    ("EEM", "VWO", "two emerging-market indices"),
    ("TLT", "IEF", "long and medium Treasuries"),
    ("IWM", "IJR", "two US small-cap indices"),
    ("QQQ", "XLK", "Nasdaq-100 and the technology sector"),
    ("HYG", "JNK", "two high-yield bond indices"),
]


@dataclass
class PairsConfig:
    """Every number here was set in advance from the standard literature, not tuned."""
    formation: int = 504        # days of history used to estimate the relationship (2 years)
    refit_every: int = 21       # re-estimate monthly
    p_value: float = 0.05       # only trade pairs that pass the cointegration test at this level
    max_half_life: float = 63   # ... and whose gap closes fast enough to be worth waiting for
    entry_z: float = 2.0        # open when the gap is 2 standard deviations from its mean
    exit_z: float = 0.0         # close when it is back at the mean
    stop_z: float = 4.0         # give up if it reaches 4: the relationship may have broken
    max_hold: int = 63          # ... or if it has not closed in three months
    signal_lag: int = 1         # decide on today's close, trade at tomorrow's
    cost: float = 0.0002        # 2 bp per unit traded, each leg
    borrow_fee: float = 0.005   # 0.5% a year to borrow the short leg
    require_cointegration: bool = True


# --- Engle-Granger, vectorised over many windows at once ------------------------

def engle_granger(y: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
    """Run the two steps above on every row of y and x (shape: windows x days)."""
    y, x = np.atleast_2d(y), np.atleast_2d(x)
    xm, ym = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    beta = ((x - xm) * (y - ym)).sum(axis=1) / ((x - xm) ** 2).sum(axis=1)
    alpha = ym[:, 0] - beta * xm[:, 0]
    gap = y - alpha[:, None] - beta[:, None] * x

    # ADF with one lag and no constant (the gap already has mean zero).
    d = np.diff(gap, axis=1)
    target, level, lagged = d[:, 1:], gap[:, 1:-1], d[:, :-1]
    s11, s12, s22 = (level ** 2).sum(1), (level * lagged).sum(1), (lagged ** 2).sum(1)
    s1y, s2y = (level * target).sum(1), (lagged * target).sum(1)
    det = s11 * s22 - s12 ** 2
    rho = (s22 * s1y - s12 * s2y) / det
    phi = (s11 * s2y - s12 * s1y) / det
    resid = target - rho[:, None] * level - phi[:, None] * lagged
    sigma2 = (resid ** 2).sum(1) / (target.shape[1] - 2)
    stat = rho / np.sqrt(sigma2 * s22 / det)

    # How fast does the gap close? Fit gap[t] - gap[t-1] = b * gap[t-1]; the gap
    # halves every -ln(2) / ln(1 + b) days.
    b = (gap[:, :-1] * d).sum(1) / (gap[:, :-1] ** 2).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        half_life = np.where((b < 0) & (b > -1), -np.log(2) / np.log1p(b), np.inf)

    return {"alpha": alpha, "beta": beta, "sd": gap.std(axis=1, ddof=2), "stat": stat,
            "half_life": half_life}


@lru_cache(maxsize=None)
def null_distribution(n_days: int, n_sims: int = 20_000, seed: int = 0) -> np.ndarray:
    """The test statistic for pairs of independent random walks, sorted ascending."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sims // 2000):
        y = np.cumsum(rng.normal(size=(2000, n_days)), axis=1)
        x = np.cumsum(rng.normal(size=(2000, n_days)), axis=1)
        out.append(engle_granger(y, x)["stat"])
    return np.sort(np.concatenate(out))


def p_values(stat: np.ndarray, n_days: int) -> np.ndarray:
    """Share of unrelated random-walk pairs that look at least this mean-reverting."""
    null = null_distribution(n_days)
    return np.searchsorted(null, stat, side="right") / len(null)


# --- Simulator ------------------------------------------------------------------

@dataclass
class PairResult:
    name: str
    returns: pd.Series                      # daily net return on the capital given to this pair
    position: pd.Series                     # +1 long the gap (long A, short B), -1 short it, 0 flat
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    fits: pd.DataFrame = field(default_factory=pd.DataFrame)   # one row per monthly re-estimation


def simulate_pair(a: pd.Series, b: pd.Series, cfg: PairsConfig, name: str = "") -> PairResult:
    """Trade one pair through time. `a` and `b` are price series.

    The relationship is re-estimated every `refit_every` days from the previous
    `formation` days only. A trade keeps the estimate it was opened with until
    it closes, so its entry and exit are judged on the same yardstick.
    """
    prices = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    la, lb = np.log(prices["a"].to_numpy()), np.log(prices["b"].to_numpy())
    ra, rb = prices["a"].pct_change().to_numpy(), prices["b"].pct_change().to_numpy()
    n, F = len(prices), cfg.formation
    decided = np.zeros(n)                   # position decided at the close of day t
    w_a, w_b = np.zeros(n), np.zeros(n)     # leg weights that go with that decision
    trades, fits = [], []

    if n > F:
        # Fit on [t-F, t) for every refit day t, all at once.
        refit_days = np.arange(F, n, cfg.refit_every)
        win_a = np.lib.stride_tricks.sliding_window_view(la, F)[refit_days - F]
        win_b = np.lib.stride_tricks.sliding_window_view(lb, F)[refit_days - F]
        eg = engle_granger(win_a, win_b)
        pv = p_values(eg["stat"], F)
        ok = (pv < cfg.p_value) & (eg["half_life"] <= cfg.max_half_life) & (eg["beta"] > 0)
        if not cfg.require_cointegration:
            ok = eg["beta"] > 0
        fits = pd.DataFrame({"p_value": pv, "half_life": eg["half_life"], "beta": eg["beta"],
                             "tradable": ok}, index=prices.index[refit_days])

        pos, k, open_fit, opened, stopped = 0.0, -1, None, None, False
        for t in range(F, n):
            if k + 1 < len(refit_days) and t >= refit_days[k + 1]:
                k += 1
            fit = open_fit if pos != 0 else k
            z = (la[t] - eg["alpha"][fit] - eg["beta"][fit] * lb[t]) / eg["sd"][fit]

            if pos == 0:
                if abs(z) < cfg.entry_z:
                    stopped = False         # after a stop-out, wait for the gap to come back in
                if ok[k] and not stopped and cfg.entry_z <= abs(z) < cfg.stop_z:
                    pos, open_fit, opened = -np.sign(z), k, t
            else:
                reason = None
                if (pos > 0 and z >= -cfg.exit_z) or (pos < 0 and z <= cfg.exit_z):
                    reason = "closed at mean"
                elif abs(z) >= cfg.stop_z:
                    reason, stopped = "stop", True
                elif t - opened >= cfg.max_hold:
                    reason = "time limit"
                if reason:
                    trades.append({"opened": prices.index[opened], "closed": prices.index[t],
                                   "side": pos, "days": t - opened, "reason": reason})
                    pos, open_fit = 0.0, None

            decided[t] = pos
            if pos != 0:                    # long A, short beta units of B, scaled to $1 gross
                beta = eg["beta"][open_fit]
                w_a[t], w_b[t] = pos / (1 + beta), -pos * beta / (1 + beta)

    # The decision made at the close of day t is traded `signal_lag` days later
    # and then earns the following day's return.
    lag = cfg.signal_lag
    hold_a, hold_b = np.roll(w_a, lag), np.roll(w_b, lag)
    hold_a[:lag] = hold_b[:lag] = 0.0
    next_a, next_b = np.roll(ra, -1), np.roll(rb, -1)   # return from close t to close t+1
    next_a[-1] = next_b[-1] = 0.0
    prev_a, prev_b = np.roll(hold_a, 1), np.roll(hold_b, 1)
    prev_a[0] = prev_b[0] = 0.0
    short_size = -(np.minimum(hold_a, 0) + np.minimum(hold_b, 0))   # how much is sold short
    net = (step_reward(hold_a, prev_a, next_a, cfg.cost) + step_reward(hold_b, prev_b, next_b, cfg.cost)
           - cfg.borrow_fee / 252 * short_size)

    position = np.roll(decided, lag)
    position[:lag] = 0.0
    trades = pd.DataFrame(trades)
    if len(trades):
        cum = pd.Series(net, index=prices.index).cumsum()
        # P&L is earned between the delayed entry and the delayed exit.
        trades["pnl"] = [cum.loc[:c].iloc[-1] - cum.loc[:o].iloc[-1]
                         for o, c in zip(trades["opened"], trades["closed"])]
    return PairResult(name, pd.Series(net, index=prices.index), pd.Series(position, index=prices.index),
                      trades, fits if isinstance(fits, pd.DataFrame) else pd.DataFrame())


def portfolio(results: list[PairResult], start: str, end: str) -> pd.Series:
    """Equal capital to every pair that exists on the day; idle capital earns nothing over cash."""
    wide = pd.DataFrame({r.name: r.returns for r in results}).loc[start:end]
    return wide.mean(axis=1)
