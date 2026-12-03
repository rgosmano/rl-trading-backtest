"""A panel of asset classes, each sized to the same risk and measured over cash.

Version 1 traded SPY alone, at a fixed size, and treated cash as earning
nothing. This module fixes three things at once:

  * 12 ETFs instead of one, so there is ~10x as much data to learn from.
  * Volatility targeting: each position is scaled by target_vol / recent_vol,
    so "long bonds" and "long emerging markets" carry similar risk and one
    network can be trained on all of them.
  * Excess returns: every return has the Treasury-bill rate subtracted. A
    long position is financed at that rate, a flat one earns exactly zero, and
    a Sharpe ratio means what it is supposed to mean.

The list was fixed before any multi-asset result was looked at: the most
liquid broad ETF in each major asset class with a start date of 2006 or earlier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_prices
from .features import make_features

UNIVERSE = [
    "SPY", "QQQ", "IWM", "EFA", "EEM",   # equities: US large, US tech, US small, developed, emerging
    "TLT", "IEF", "LQD", "TIP",          # bonds: long Treasury, mid Treasury, corporate, inflation-linked
    "GLD", "VNQ", "DBC",                 # gold, real estate, broad commodities
]
TARGET_VOL = 0.10    # annualised volatility each position is sized to
MAX_LEVERAGE = 2.0   # cap on that sizing, so a very quiet asset is not levered without limit
VOL_WINDOW = 63


def load_cash_rate() -> pd.Series:
    """Daily cash return implied by the 13-week Treasury bill yield (Yahoo ^IRX, in percent)."""
    annual_yield = load_prices("^IRX").clip(lower=0.0) / 100.0
    return (annual_yield / 252.0).rename("cash")


ASSET_CLASS = {
    "SPY": "equity", "QQQ": "equity", "IWM": "equity", "EFA": "equity", "EEM": "equity",
    "TLT": "bond", "IEF": "bond", "LQD": "bond", "TIP": "bond",
    "GLD": "real", "VNQ": "real", "DBC": "real",
}
MARKET_TICKER = "SPY"
MARKET_FEATURES = ["mom_21", "vol_ratio", "drawdown"]


def context_features(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Features about an asset's surroundings rather than its own price history.

    cls_*        -- which asset class this is, so the shared network can treat
                    bonds differently from equities
    mkt_*        -- the state of the equity market (SPY's 1-month momentum,
                    volatility regime and drawdown), visible to every asset
    xs_mom_rank  -- where this asset's 12-month momentum ranks among the
                    universe that day, from -1 (worst) to +1 (best)

    Everything here is as of the close of day t; build_asset applies the lag.
    """
    market = make_features(load_prices(MARKET_TICKER))[MARKET_FEATURES].add_prefix("mkt_")
    mom = pd.DataFrame({t: make_features(load_prices(t))["mom_252"] for t in tickers})
    n = mom.notna().sum(axis=1)
    rank = mom.rank(axis=1).sub(1).div((n - 1).where(n > 1), axis=0) * 2 - 1  # -1 .. +1
    rank = rank.where(n >= 3, 0.0)  # a rank among fewer than three assets says nothing
    out = {}
    for t in tickers:
        idx = load_prices(t).index
        ctx = market.reindex(idx).ffill()
        for cls in ("equity", "bond", "real"):
            ctx[f"cls_{cls}"] = 1.0 if ASSET_CLASS[t] == cls else 0.0
        ctx["xs_mom_rank"] = rank[t].reindex(idx)  # NaN until the asset has a year of history
        out[t] = ctx
    return out


def build_asset(ticker: str, signal_lag: int = 1, cash: pd.Series | None = None,
                context: pd.DataFrame | None = None, live: bool = False) -> pd.DataFrame:
    """One asset's dataset. Row t holds only what is known `signal_lag` days before the trade.

    features  -- as in features.py
    weight    -- position size for a full long: target_vol / trailing volatility
    ret_next  -- next-day return minus the cash rate
    """
    close = load_prices(ticker)
    cash = load_cash_rate() if cash is None else cash
    ret = close.pct_change()
    vol = ret.rolling(VOL_WINDOW).std() * np.sqrt(252)
    weight = (TARGET_VOL / vol).clip(upper=MAX_LEVERAGE).shift(signal_lag).rename("weight")
    # The bill yield quoted on day t is what cash earns from t to t+1.
    cash_today = cash.reindex(close.index).ffill().fillna(0.0)
    ret_next = (ret.shift(-1) - cash_today).rename("ret_next")
    feats = make_features(close)
    if context is not None:
        feats = pd.concat([feats, context.reindex(close.index)], axis=1)
    if not live:
        return pd.concat([feats.shift(signal_lag), weight, ret_next], axis=1).dropna()

    # Live use: also keep the rows a backtest has to drop because their return has
    # not happened yet. With a one-day lag, the features for the *next* session are
    # already known after today's close, so the frame is extended by `signal_lag`
    # business days. Those rows have ret_next = NaN.
    future = pd.bdate_range(close.index[-1], periods=signal_lag + 1)[1:]
    index = close.index.append(future)
    vol_w = (TARGET_VOL / vol).clip(upper=MAX_LEVERAGE).reindex(index).shift(signal_lag).rename("weight")
    df = pd.concat([feats.reindex(index).shift(signal_lag), vol_w, ret_next.reindex(index)], axis=1)
    return df.dropna(subset=[c for c in df.columns if c != "ret_next"])


def build_panel(tickers: list[str] = UNIVERSE, signal_lag: int = 1,
                context: bool = False, live: bool = False) -> dict[str, pd.DataFrame]:
    cash = load_cash_rate()
    ctx = context_features(tickers) if context else {t: None for t in tickers}
    return {t: build_asset(t, signal_lag, cash, ctx[t], live) for t in tickers}


FEATURE_COLUMNS_EXCLUDED = ["weight", "ret_next", "rel_ret"]


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    return df.drop(columns=FEATURE_COLUMNS_EXCLUDED, errors="ignore").to_numpy()
