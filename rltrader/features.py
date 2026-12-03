"""State features, built so that row t only ever uses prices up to the close of day t.

Every feature is scale-free (a return divided by a volatility, or a ratio), so
the same network can read 1995 and 2025 without being told the price level.
tests/test_no_lookahead.py checks the "only past data" property directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MOMENTUM_WINDOWS = (1, 5, 21, 63, 252)
WARMUP_DAYS = 252  # longest lookback; rows before this are NaN and get dropped
CLIP = 5.0


def make_features(close: pd.Series) -> pd.DataFrame:
    logp = np.log(close)
    ret = close.pct_change()
    vol21 = ret.rolling(21).std()
    vol63 = ret.rolling(63).std()
    vol252 = ret.rolling(252).std()

    f = pd.DataFrame(index=close.index)

    # Momentum over k days, in units of "how many standard deviations was that move".
    for k in MOMENTUM_WINDOWS:
        f[f"mom_{k}"] = (logp - logp.shift(k)) / (vol63 * np.sqrt(k))

    # Is volatility currently high or low relative to the past year?
    f["vol_ratio"] = np.log(vol21 / vol252)

    # Distance from moving averages, again in volatility units.
    for k in (50, 200):
        sma = close.rolling(k).mean()
        f[f"sma_gap_{k}"] = (close / sma - 1.0) / (vol63 * np.sqrt(k))

    # RSI(14), rescaled from [0, 100] to [-1, 1].
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = (gain / (gain + loss)).fillna(0.5) * 2.0 - 1.0
    f.loc[gain.isna(), "rsi_14"] = np.nan

    # Drawdown from the one-year high, in annual-volatility units.
    f["drawdown"] = (close / close.rolling(252).max() - 1.0) / (vol252 * np.sqrt(252))

    return f.clip(-CLIP, CLIP)


def build_dataset(close: pd.Series, signal_lag: int = 1) -> pd.DataFrame:
    """Line features up against the return they are allowed to trade.

    Row t holds:
      features  -- information through the close of day t - signal_lag
      ret_next  -- the return from the close of day t to the close of day t+1

    signal_lag=0 assumes you can compute the signal from today's close and also
    trade at that same close. signal_lag=1 (the default) waits a full day, which
    is conservative: the position held over day t+1 was decided from data that
    was already a day old when the trade went in.
    """
    feats = make_features(close).shift(signal_lag)
    ret_next = close.pct_change().shift(-1).rename("ret_next")
    return pd.concat([feats, ret_next], axis=1).dropna()
