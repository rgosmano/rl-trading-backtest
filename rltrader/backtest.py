"""Backtest accounting, performance metrics, baseline strategies, and a bootstrap test.

Every strategy, RL or rule-based, is reduced to a daily series of positions in
{-1, 0, +1} and pushed through the same `backtest` function, so they all face
identical costs and identical timing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .env import step_reward

TRADING_DAYS = 252


def backtest(positions: pd.Series, ret_next: pd.Series, cost: float) -> pd.DataFrame:
    """Daily P&L of holding positions[t] from the close of day t to the close of day t+1.

    The strategy starts flat, so entering the first position is charged too.
    """
    pos = positions.reindex(ret_next.index).astype(float)
    prev = pos.shift(1).fillna(0.0)
    net = step_reward(pos, prev, ret_next, cost)
    return pd.DataFrame({"position": pos, "net": net, "traded": (pos - prev).abs()})


def metrics(net: pd.Series, positions: pd.Series | None = None) -> dict:
    """Standard performance statistics from daily net returns (risk-free rate taken as 0)."""
    net = net.dropna()
    years = len(net) / TRADING_DAYS
    equity = (1.0 + net).cumprod()
    vol = net.std() * np.sqrt(TRADING_DAYS)
    downside = np.sqrt((net.clip(upper=0) ** 2).mean()) * np.sqrt(TRADING_DAYS)
    drawdown = equity / equity.cummax() - 1.0
    out = {
        "cagr": equity.iloc[-1] ** (1.0 / years) - 1.0,
        "ann_vol": vol,
        "sharpe": net.mean() * TRADING_DAYS / vol if vol > 0 else 0.0,
        "sortino": net.mean() * TRADING_DAYS / downside if downside > 0 else 0.0,
        "max_drawdown": drawdown.min(),
    }
    if positions is not None:
        pos = positions.reindex(net.index)
        out["trades_per_year"] = pos.diff().abs().fillna(pos.abs()).sum() / years
        out["pct_long"] = (pos > 0).mean()
        out["pct_flat"] = (pos == 0).mean()
        out["pct_short"] = (pos < 0).mean()
    return out


# --- Baselines -------------------------------------------------------------
# Each returns the position to hold over the next day, on the full price index.
# `lag` matches features.build_dataset: the signal for day t uses closes through t - lag.

def buy_and_hold(close: pd.Series, lag: int = 1) -> pd.Series:
    return pd.Series(1.0, index=close.index)


def sma_crossover(close: pd.Series, lag: int = 1, fast: int = 50, slow: int = 200) -> pd.Series:
    """Long when the fast moving average is above the slow one, otherwise flat."""
    signal = (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(float)
    return signal.shift(lag)


def time_series_momentum(close: pd.Series, lag: int = 1, lookback: int = 252) -> pd.Series:
    """Long if the trailing one-year return is positive, short if negative."""
    return np.sign(close / close.shift(lookback) - 1.0).shift(lag)


def random_positions(index: pd.Index, seed: int, switch_prob: float = 0.05) -> pd.Series:
    """Hold a random position, re-drawing it with probability switch_prob each day.

    A lower bound: it shows what costs alone do to a strategy with no information.
    """
    rng = np.random.default_rng(seed)
    pos = np.empty(len(index))
    current = rng.choice([-1.0, 0.0, 1.0])
    for t in range(len(index)):
        if rng.random() < switch_prob:
            current = rng.choice([-1.0, 0.0, 1.0])
        pos[t] = current
    return pd.Series(pos, index=index)


# --- Is the difference real? ------------------------------------------------

def _sharpe(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=-1, ddof=1)
    return np.where(sd > 0, x.mean(axis=-1) / np.where(sd > 0, sd, 1.0), 0.0) * np.sqrt(TRADING_DAYS)


def bootstrap_sharpe_difference(
    strategy: pd.Series, benchmark: pd.Series,
    n_boot: int = 5000, block: int = 21, seed: int = 0,
) -> dict:
    """Circular block bootstrap of Sharpe(strategy) - Sharpe(benchmark).

    Days are resampled in blocks of `block` consecutive days (so volatility
    clustering survives) and the same days are used for both series (so their
    correlation survives). Returns the point estimate, a 95% interval, and the
    share of resamples in which the strategy did not beat the benchmark.
    """
    a, b = strategy.align(benchmark, join="inner")
    a, b = a.to_numpy(), b.to_numpy()
    n = len(a)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    diffs = _sharpe(a[idx]) - _sharpe(b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "sharpe_diff": float(_sharpe(a) - _sharpe(b)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "prob_not_better": float((diffs <= 0).mean()),
    }
