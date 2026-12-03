"""Paper trading: follow the frozen version 2 agent forward in time, with no real money.

Run it once after each US market close:

    python paper_trade.py

Each run:
  1. downloads the latest prices into data_live/ (the research data in data/ is never touched),
  2. loads this year's models, training them on the first run of the year from data
     that ends the previous December (exactly the walk-forward recipe from the backtest),
  3. writes the positions for the next session into paper/ledger.csv,
  4. scores every past ledger entry against what the market then did, next to the
     passive benchmark (long all 12 assets at equal risk).

The ledger is append-only. A position is written once and never revised, even if
Yahoo later adjusts its price history. Each row is tagged:

  live      recorded before the session it applies to. This is the real forward test.
  backfill  recorded after the fact (the days between 1 January and your first run,
            or any days you skipped). The models still never saw these days, but a
            backfilled row could in principle be recomputed, so it is weaker evidence.

Nothing here places an order. It is a record of what the agent would have done.
"""

from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from rltrader import data, plots
from rltrader.backtest import TRADING_DAYS, metrics
from rltrader.fullinfo import FullInfoConfig
from rltrader.portfolio import asset_returns, make_panel_folds, train_fold_ensemble
from rltrader.train import greedy_positions, q_table
from rltrader.universe import UNIVERSE, build_panel, feature_matrix

PAPER_DIR = data.ROOT / "paper"
LEDGER = PAPER_DIR / "ledger.csv"
AGENT = "RL agent (ensemble)"
BENCH = "Long only, equal risk"
MARKET_TZ = ZoneInfo("America/New_York")


def refresh_prices(tickers: list[str]) -> pd.Timestamp:
    """Download fresh history for every ticker; return the last completed session."""
    now = datetime.now(MARKET_TZ)
    today = pd.Timestamp(now.date())
    session_still_open = now.weekday() < 5 and now.hour * 60 + now.minute < 16 * 60 + 20
    last = None
    for ticker in tickers:
        close = data.load_prices(ticker, refresh=True)
        if session_still_open and close.index[-1] == today:
            # Today's bar is not final until the close. Using it would be a form of lookahead.
            close = close.iloc[:-1]
            close.rename("close").to_frame().to_csv(data.LIVE_DIR / f"{ticker}.csv")
        if ticker != "^IRX":
            last = close.index[-1] if last is None else min(last, close.index[-1])
    return last


def models_for_year(year: int, panel: dict[str, pd.DataFrame], cfg: FullInfoConfig,
                    seeds: list[int], workers: int):
    """This year's ensemble, trained once and then frozen on disk."""
    path = PAPER_DIR / f"models_{year}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    fold = make_panel_folds(panel, year, year)[0]
    print(f"Training {len(seeds)} models for {year} on {min(df.index[0] for df in fold.train.values()).year}"
          f"-{year - 2}, validated on {year - 1} ...")
    models, margin = train_fold_ensemble(fold, cfg, seeds, workers)
    bundle = {"year": year, "models": models, "margin": margin, "tickers": list(fold.test),
              "trained_at": datetime.now().isoformat(timespec="seconds"),
              "data_through": str(max(df.index[-1] for df in fold.val.values()).date())}
    path.write_bytes(pickle.dumps(bundle))
    return bundle


def load_ledger() -> pd.DataFrame:
    if LEDGER.exists():
        return pd.read_csv(LEDGER, parse_dates=["date"])
    return pd.DataFrame(columns=["date", "ticker", "signal", "weight", "phase", "recorded_at"])


def extend_ledger(ledger: pd.DataFrame, bundle: dict, panel: dict[str, pd.DataFrame],
                  cfg: FullInfoConfig, last_close: pd.Timestamp) -> pd.DataFrame:
    """Append positions for every session not yet in the ledger. Existing rows are left alone."""
    stamp = datetime.now().isoformat(timespec="seconds")
    new_rows = []
    for ticker in bundle["tickers"]:
        df = panel[ticker]
        df = df[df.index.year == bundle["year"]]
        done = ledger[ledger["ticker"] == ticker].sort_values("date")
        if len(done):
            df = df[df.index > done["date"].iloc[-1]]
            held = float(done["signal"].iloc[-1])   # continue from the position on record
        else:
            held = 0.0                              # the paper account starts flat
        if df.empty:
            continue
        qtab = q_table(bundle["models"], feature_matrix(df))
        signals = greedy_positions(qtab, held, bundle["margin"], cfg.allowed)
        for date, signal, weight in zip(df.index, signals, df["weight"]):
            new_rows.append({"date": date, "ticker": ticker, "signal": signal, "weight": weight,
                             "phase": "live" if date > last_close else "backfill",
                             "recorded_at": stamp})
    if new_rows:
        added = pd.DataFrame(new_rows)
        ledger = added if ledger.empty else pd.concat([ledger, added], ignore_index=True)
        ledger["date"] = pd.to_datetime(ledger["date"])  # same type whether read from disk or just built
        ledger.to_csv(LEDGER, index=False)
    return ledger


def score(ledger: pd.DataFrame, panel: dict[str, pd.DataFrame], cost: float) -> pd.DataFrame:
    """Daily return over cash of the agent and the benchmark, for sessions that have finished."""
    agent, bench = {}, {}
    for ticker, rows in ledger.groupby("ticker"):
        signal = rows.set_index("date")["signal"].astype(float)
        df = panel[ticker]
        finished = signal.index[df.loc[signal.index, "ret_next"].notna()]
        if len(finished) == 0:
            continue
        agent[ticker] = asset_returns(signal.loc[finished], df, cost)
        bench[ticker] = asset_returns(pd.Series(1.0, index=finished), df, cost)
    out = pd.DataFrame({AGENT: pd.DataFrame(agent).mean(axis=1), BENCH: pd.DataFrame(bench).mean(axis=1)})
    phase = ledger.drop_duplicates("date").set_index("date")["phase"]
    out["phase"] = phase.reindex(out.index)
    return out


def describe(net: pd.DataFrame) -> dict:
    rows = {}
    for name in (AGENT, BENCH):
        r = net[name]
        m = metrics(r) if len(r) > 1 else {"sharpe": np.nan, "ann_vol": np.nan, "max_drawdown": np.nan}
        rows[name] = {"return_over_cash": float((1 + r).prod() - 1), "ann_vol": m["ann_vol"],
                      "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"],
                      "share_of_days_up": float((r > 0).mean())}
    return rows


def next_orders(ledger: pd.DataFrame, bundle: dict, capital: float) -> pd.DataFrame:
    """Target holdings for the next session, and the change from the session before."""
    n = len(bundle["tickers"])
    rows = []
    for ticker in bundle["tickers"]:
        h = ledger[ledger["ticker"] == ticker].sort_values("date")
        target = h["signal"].iloc[-1] * h["weight"].iloc[-1] / n
        current = h["signal"].iloc[-2] * h["weight"].iloc[-2] / n if len(h) > 1 else 0.0
        rows.append({"ticker": ticker, "for_session": h["date"].iloc[-1].date(),
                     "view": {1.0: "long", 0.0: "flat", -1.0: "short"}[float(h["signal"].iloc[-1])],
                     "target_pct": 100 * target, "current_pct": 100 * current,
                     "change_pct": 100 * (target - current), "change_dollars": capital * (target - current)})
    return pd.DataFrame(rows).set_index("ticker")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=10_000, help="size of the pretend account, in dollars")
    ap.add_argument("--cost-bps", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-refresh", action="store_true", help="reuse the prices already in data_live/")
    args = ap.parse_args()

    PAPER_DIR.mkdir(exist_ok=True)
    data.use_live_data()
    cost = args.cost_bps / 1e4
    cfg = FullInfoConfig(cost=cost)

    if args.no_refresh:
        last_close = min(data.load_prices(t).index[-1] for t in UNIVERSE)
    else:
        last_close = refresh_prices(UNIVERSE + ["^IRX"])
    panel = build_panel(UNIVERSE, signal_lag=1, live=True)
    next_session = max(df.index[-1] for df in panel.values())

    bundle = models_for_year(next_session.year, panel, cfg, list(range(args.seeds)), args.workers)
    ledger = extend_ledger(load_ledger(), bundle, panel, cfg, last_close)
    net = score(ledger, panel, cost)
    net.to_csv(PAPER_DIR / "daily_pnl.csv")

    orders = next_orders(ledger, bundle, args.capital)
    orders.to_csv(PAPER_DIR / "next_session_orders.csv")

    live = net[net["phase"] == "live"]
    report = {
        "as_of_close": str(last_close.date()), "next_session": str(next_session.date()),
        "models_trained_on_data_through": bundle["data_through"],
        "all_sessions": {"days": len(net), **describe(net)},
        "live_sessions_only": {"days": len(live), **describe(live)} if len(live) else {"days": 0},
    }
    (PAPER_DIR / "summary.json").write_text(json.dumps(report, indent=2, default=float))
    if len(net) > 1:
        first_live = live.index[0] if len(live) else None
        plots.plot_paper(net[[AGENT, BENCH]], first_live, PAPER_DIR / "paper_equity.png")

    # ---- Report --------------------------------------------------------------
    pd.set_option("display.width", 200)
    print(f"\nPrices through the close of {last_close.date()}. "
          f"Models frozen on data through {bundle['data_through']}.")
    print(f"\nTarget holdings for the session of {next_session.date()} "
          f"(pretend account of ${args.capital:,.0f}; trade at that day's close):")
    shown = orders[["view", "target_pct", "change_pct", "change_dollars"]].copy()
    print(shown.round({"target_pct": 1, "change_pct": 1, "change_dollars": 0}).to_string())
    gross = orders["target_pct"].abs().sum()
    print(f"Total exposure {gross:.0f}% of the account"
          + (" (above 100% means borrowing; a cash account cannot hold this)." if gross > 100 else "."))

    def show(label: str, part: pd.DataFrame) -> None:
        if len(part) < 2:
            print(f"\n{label}: {len(part)} finished session(s) so far. Nothing to report yet.")
            return
        d = describe(part)
        print(f"\n{label}: {len(part)} sessions, {part.index[0].date()} to {part.index[-1].date()}")
        tbl = pd.DataFrame(d).T
        tbl[["return_over_cash", "ann_vol", "max_drawdown", "share_of_days_up"]] *= 100
        print(tbl.round(2).rename(columns={"return_over_cash": "return over cash %", "ann_vol": "ann. vol %",
                                           "max_drawdown": "max drawdown %",
                                           "share_of_days_up": "days up %"}).to_string())
        se = np.sqrt(TRADING_DAYS / len(part))
        print(f"With {len(part)} days, a Sharpe ratio is only known to within about +/-{2 * se:.1f}. "
              + ("That is far too wide to conclude anything." if se > 0.5 else ""))

    show("Since 1 January (models never saw these days)", net)
    show("Live sessions only (recorded before they happened)", live)
    print("\nThis is a paper record. No orders were placed, and none of it is investment advice.")


if __name__ == "__main__":
    main()
