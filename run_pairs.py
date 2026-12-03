"""Version 4: hypothesis-first pairs trading on 24 pre-registered pairs.

The pairs (rltrader/pairs.py) were chosen for economic reasons before any
result was seen, and every rule (2-sigma entry, exit at the mean, 2-year
formation window, monthly re-estimation) is the standard textbook setting.
Nothing here was tuned.

  development  2008-2016   prices after 2016 are not even loaded
  holdout      2017-2025   run once the design is frozen

Run:  python run_pairs.py                (development -> results_v4_dev/)
      python run_pairs.py --holdout      (2017-2025   -> results_v4_holdout/)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from rltrader import plots
from rltrader.backtest import TRADING_DAYS, bootstrap_sharpe_difference, metrics
from rltrader.data import load_prices
from rltrader.pairs import PAIRS, PairsConfig, portfolio, simulate_pair
from rltrader.universe import TARGET_VOL, load_cash_rate
from run_portfolio import DEV_YEARS, HOLDOUT_YEARS, alpha_beta

MAIN = "Pairs portfolio"
PLACEBO = "Mismatched pairs (placebo)"
NOFILTER = "No cointegration filter"


def run(pairs, cfg: PairsConfig, end: str):
    out = []
    for a, b, _ in pairs:
        pa, pb = load_prices(a).loc[:end], load_prices(b).loc[:end]
        out.append(simulate_pair(pa, pb, cfg, name=f"{a}/{b}"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    first, last = HOLDOUT_YEARS if args.holdout else DEV_YEARS
    start, end = f"{first}-01-01", f"{last}-12-31"
    out = Path(args.out or ("results_v4_holdout" if args.holdout else "results_v4_dev"))
    out.mkdir(exist_ok=True)
    cfg = PairsConfig()

    results = run(PAIRS, cfg, end)
    # Placebo: the same rules on pairs with no economic link (each A with the next pair's B).
    shuffled = [(PAIRS[i][0], PAIRS[(i + 1) % len(PAIRS)][1], "") for i in range(len(PAIRS))]
    placebo = run(shuffled, cfg, end)
    nofilter = run(PAIRS, replace(cfg, require_cointegration=False), end)

    port = {MAIN: portfolio(results, start, end), PLACEBO: portfolio(placebo, start, end),
            NOFILTER: portfolio(nofilter, start, end)}
    table = pd.DataFrame({name: metrics(net) for name, net in port.items()}).T

    # --- Per pair ----------------------------------------------------------------
    rows = []
    for (a, b, why), r in zip(PAIRS, results):
        net, pos = r.returns.loc[start:end], r.position.loc[start:end]
        tr = r.trades[(r.trades["opened"] >= start) & (r.trades["opened"] <= end)] if len(r.trades) else r.trades
        fits = r.fits.loc[start:end] if len(r.fits) else r.fits
        rows.append({
            "pair": r.name, "why": why,
            "sharpe": metrics(net)["sharpe"] if len(net) > 1 and net.std() > 0 else np.nan,
            "total_return": float((1 + net).prod() - 1) if len(net) else np.nan,
            "trades": len(tr),
            "win_rate": float((tr["pnl"] > 0).mean()) if len(tr) else np.nan,
            "avg_days": float(tr["days"].mean()) if len(tr) else np.nan,
            "time_in_market": float((pos != 0).mean()) if len(pos) else np.nan,
            "months_cointegrated": float(fits["tradable"].mean()) if len(fits) else np.nan,
        })
    pair_table = pd.DataFrame(rows).set_index("pair")

    all_trades = pd.concat([r.trades.assign(pair=r.name) for r in results if len(r.trades)])
    all_trades = all_trades[(all_trades["opened"] >= start) & (all_trades["opened"] <= end)]
    by_reason = all_trades.groupby("reason")["pnl"].agg(["count", "mean", lambda s: (s > 0).mean()])
    by_reason.columns = ["trades", "avg_pnl", "win_rate"]

    cost_table = pd.Series({
        bps: metrics(portfolio(run(PAIRS, replace(cfg, cost=bps / 1e4), end), start, end))["sharpe"]
        for bps in (0, 1, 2, 5, 10)}, name="sharpe")
    cost_table.index.name = "cost_bps"

    yearly = pd.DataFrame({name: (1 + port[name]).groupby(port[name].index.year).prod() - 1
                           for name in (MAIN, PLACEBO)})
    yearly.index.name = "year"

    spy = (load_prices("SPY").pct_change() - load_cash_rate().reindex(load_prices("SPY").index).ffill()
           ).reindex(port[MAIN].index).fillna(0.0)
    zero = pd.Series(0.0, index=port[MAIN].index)
    summary = {
        "period": "holdout" if args.holdout else "development", "start": start, "end": end,
        "config": {k: v for k, v in vars(cfg).items()},
        "n_pairs": len(PAIRS), "n_trades": int(len(all_trades)),
        "trade_win_rate": float((all_trades["pnl"] > 0).mean()),
        "avg_trade_pnl": float(all_trades["pnl"].mean()),
        "avg_trade_days": float(all_trades["days"].mean()),
        "pairs_with_positive_return": int((pair_table["total_return"] > 0).sum()),
        "pairs_traded": int((pair_table["trades"] > 0).sum()),
        "avg_share_of_pairs_in_market": float(np.mean([(r.position.loc[start:end] != 0).mean() for r in results])),
        "sharpe_vs_zero_bootstrap": bootstrap_sharpe_difference(port[MAIN], zero),
        "placebo_sharpe_vs_zero_bootstrap": bootstrap_sharpe_difference(port[PLACEBO], zero),
        "main_vs_placebo_bootstrap": bootstrap_sharpe_difference(port[MAIN], port[PLACEBO]),
        "vs_spy": alpha_beta(port[MAIN], spy),
        "years_positive": int((yearly[MAIN] > 0).sum()), "n_years": len(yearly),
    }

    table.to_csv(out / "metrics.csv")
    pair_table.to_csv(out / "per_pair.csv")
    by_reason.to_csv(out / "trades_by_exit.csv")
    all_trades.to_csv(out / "trades.csv", index=False)
    cost_table.to_csv(out / "cost_sensitivity.csv")
    yearly.to_csv(out / "yearly_returns.csv")
    pd.DataFrame(port).to_csv(out / "daily_net_returns.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    def rescale(net: pd.Series) -> pd.Series:
        sd = net.std() * np.sqrt(TRADING_DAYS)
        return (1 + net * (TARGET_VOL / sd if sd > 0 else 0.0)).cumprod()

    span = f"{first}–{last}"
    label = "Holdout years" if args.holdout else "Development years"
    thin = [rescale(r.returns.loc[start:end]) for r in results if (r.returns.loc[start:end] != 0).any()]
    plots.plot_equity({name: rescale(net) for name, net in port.items()}, thin, out / "equity_curves.png",
                      f"{label} {span}. 24 pre-registered pairs, after 2 bp costs and borrow fees. "
                      "Each line rescaled to 10% volatility.",
                      title="Pairs trading: growth of $1 above cash", thin_label="Individual pairs")
    plots.plot_yearly(yearly, out / "yearly_returns.png",
                      f"{label}. After costs, at each portfolio's own volatility.")

    pd.set_option("display.width", 220)
    print(f"\n== {label} {first}-{last} ==")
    print(table.round(3).to_string())
    print("\n== Per pair ==")
    print(pair_table.drop(columns="why").round(3).to_string())
    print("\n== Trades by how they ended ==")
    print(by_reason.round(4).to_string())
    print("\n== Sharpe by cost per leg (bps) ==")
    print(cost_table.round(3).to_string())
    print("\n== Yearly returns (%) ==")
    print((yearly * 100).round(2).to_string())
    print("\n" + json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2, default=float))


if __name__ == "__main__":
    main()
