"""Market-neutral framing: the agent is paid only for picking winners among the assets.

Version 2 was rewarded with raw profit, so it learned the easiest profitable
thing: be long everything. That is a risk premium anyone can buy, not skill.

Here every asset's return has the average return of all active assets
subtracted from it before the agent sees it:

    relative return of asset i  =  (its volatility-scaled return)  -  (the average across assets)

Being long everything now earns exactly zero, by construction. The only way
to make money is to be long the assets that beat the average and short the
ones that lag it. Features are made relative in the same way (an asset's
momentum minus the average momentum, and so on), so the agent is looking at
"how does this asset compare with the others", which is what it is paid for.

The resulting portfolio is long some assets and short others in equal
measure. Its profit is whatever is left once market direction is removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REL = "rel_ret"
MIN_ASSETS = 3  # "relative to the others" needs others


def relative_panel(panel: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Re-express a panel from universe.build_panel in cross-sectional terms.

    Every column keeps its timing: features in row t were already lagged, and
    subtracting a same-day cross-sectional mean uses no later information.
    """
    feature_cols = [c for c in next(iter(panel.values())).columns if c not in ("weight", "ret_next")]
    scaled = pd.DataFrame({t: df["weight"] * df["ret_next"] for t, df in panel.items()})
    n_active = scaled.notna().sum(axis=1)
    basket = scaled.mean(axis=1)
    relative = {}
    for col in feature_cols:
        wide = pd.DataFrame({t: df[col] for t, df in panel.items()})
        relative[col] = wide.sub(wide.mean(axis=1), axis=0)

    out = {}
    for t, df in panel.items():
        d = pd.DataFrame({col: relative[col][t] for col in feature_cols}).reindex(df.index)
        d["weight"], d["ret_next"] = df["weight"], df["ret_next"]
        d[REL] = (scaled[t] - basket).reindex(df.index)
        out[t] = d[n_active.reindex(df.index) >= MIN_ASSETS].dropna()
    return out


def neutralise(signals: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Subtract the day's average signal, so longs and shorts balance.

    Earning `signal * relative return` on every asset is the same thing as
    holding `signal - average signal` in every asset. This turns the agent's
    per-asset views into the positions actually held.
    """
    wide = pd.DataFrame(signals)
    centred = wide.sub(wide.mean(axis=1), axis=0)
    return {t: centred[t].dropna() for t in wide}


def cross_sectional_momentum(panel_rel: dict[str, pd.DataFrame],
                             index_by_ticker: dict[str, pd.Index]) -> dict[str, pd.Series]:
    """Baseline: long assets whose 12-month momentum is above the average, short those below."""
    return {t: np.sign(panel_rel[t]["mom_252"]).reindex(idx) for t, idx in index_by_ticker.items()}
