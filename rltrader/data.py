"""Price data: download once from Yahoo Finance, then always read the cached CSV.

Caching matters for reproducibility. Yahoo revises adjusted prices whenever a
dividend is paid, so two downloads on different days give slightly different
histories. Every result in this project is computed from the CSV in data/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = ROOT / "data"        # frozen at the end of 2025; every backtest reads this
LIVE_DIR = ROOT / "data_live"       # refreshed by paper_trade.py; never read by a backtest
RESEARCH_END = "2026-01-01"

DATA_DIR = RESEARCH_DIR             # which cache load_prices reads (see use_live_data)
_END: str | None = RESEARCH_END


def use_live_data() -> None:
    """Point load_prices at the live cache, with no end date. Only paper_trade.py calls this."""
    global DATA_DIR, _END
    DATA_DIR, _END = LIVE_DIR, None


def load_prices(
    ticker: str = "SPY",
    start: str = "1993-01-01",
    refresh: bool = False,
) -> pd.Series:
    """Return the dividend/split-adjusted daily close as a Series indexed by date."""
    end = _END
    path = DATA_DIR / f"{ticker}.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, index_col="date", parse_dates=True)
        return df["close"].astype(float)

    import yfinance as yf  # imported lazily so the rest of the project runs offline

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,  # total-return prices: dividends are reinvested
        progress=False,
        multi_level_index=False,
    )
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    close = raw["Close"].dropna().astype(float)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "date"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    close.rename("close").to_frame().to_csv(path)
    return close.rename("close")
