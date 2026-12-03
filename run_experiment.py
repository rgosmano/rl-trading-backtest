"""Walk-forward backtest of the RL agent on real prices, against simple baselines.

Run:  python run_experiment.py                 (main result, written to results/)
      python run_experiment.py --lag 0 --out results_lag0     (robustness check)

Everything is seeded and the price file is cached, so re-running reproduces
the numbers exactly.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rltrader import plots
from rltrader.backtest import (backtest, bootstrap_sharpe_difference, buy_and_hold, metrics,
                               random_positions, sma_crossover, time_series_momentum)
from rltrader.data import load_prices
from rltrader.features import build_dataset
from rltrader.train import TrainConfig
from rltrader.walkforward import make_folds, run_walkforward

RL = "RL agent (ensemble)"
BH = "Buy and hold"
SMA = "SMA 50/200"
MOM = "12-month momentum"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="SPY")
    ap.add_argument("--lag", type=int, default=1, help="days between signal and trade")
    ap.add_argument("--cost-bps", type=float, default=2.0)
    ap.add_argument("--first-test-year", type=int, default=2006)
    ap.add_argument("--last-test-year", type=int, default=2025)
    ap.add_argument("--train-years", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    cost = args.cost_bps / 1e4
    cfg = TrainConfig(cost=cost)
    seeds = list(range(args.seeds))

    close = load_prices(args.ticker)
    ds = build_dataset(close, signal_lag=args.lag)
    folds = make_folds(ds, args.first_test_year, args.last_test_year, args.train_years)
    print(f"{args.ticker}: {len(folds)} test years x {len(seeds)} seeds = "
          f"{len(folds) * len(seeds)} training runs")

    t0 = time.time()
    wf = run_walkforward(folds, cfg, seeds, n_workers=args.workers)
    print(f"trained in {time.time() - t0:.0f}s")

    test_index = wf["ensemble_positions"].index
    ret_next = ds.loc[test_index, "ret_next"]

    # --- Every strategy goes through the same backtest function ---------------
    positions = {
        RL: wf["ensemble_positions"],
        BH: buy_and_hold(close, args.lag).reindex(test_index),
        SMA: sma_crossover(close, args.lag).reindex(test_index),
        MOM: time_series_momentum(close, args.lag).reindex(test_index),
    }
    bts = {name: backtest(pos, ret_next, cost) for name, pos in positions.items()}
    table = pd.DataFrame({name: metrics(bt["net"], bt["position"]) for name, bt in bts.items()}).T

    seed_bts = {s: backtest(p, ret_next, cost) for s, p in wf["seed_positions"].items()}
    seed_table = pd.DataFrame({s: metrics(bt["net"], bt["position"]) for s, bt in seed_bts.items()}).T
    seed_table.index.name = "seed"

    random_sharpes = [metrics(backtest(random_positions(test_index, s), ret_next, cost)["net"])["sharpe"]
                      for s in range(200)]

    # --- Is the agent distinguishable from buy and hold? -----------------------
    boot = bootstrap_sharpe_difference(bts[RL]["net"], bts[BH]["net"])

    # --- Cost sensitivity: same trades, different assumed cost ----------------
    cost_rows = {}
    for bps in (0, 1, 2, 5, 10, 20):
        cost_rows[bps] = {name: metrics(backtest(positions[name], ret_next, bps / 1e4)["net"])["sharpe"]
                          for name in (RL, BH, SMA, MOM)}
    cost_table = pd.DataFrame(cost_rows).T
    cost_table.index.name = "cost_bps"

    # --- Year by year ----------------------------------------------------------
    yearly = pd.DataFrame({
        name: (1 + bts[name]["net"]).groupby(test_index.year).prod() - 1 for name in (RL, BH)})
    yearly.index.name = "year"

    # --- Save ------------------------------------------------------------------
    table.to_csv(out / "metrics.csv")
    seed_table.to_csv(out / "seed_metrics.csv")
    cost_table.to_csv(out / "cost_sensitivity.csv")
    yearly.to_csv(out / "yearly_returns.csv")
    pd.DataFrame({name: bt["net"] for name, bt in bts.items()}).to_csv(out / "daily_net_returns.csv")
    pd.DataFrame(positions).to_csv(out / "positions.csv")
    summary = {
        "ticker": args.ticker, "signal_lag_days": args.lag, "cost_bps": args.cost_bps,
        "test_start": str(test_index[0].date()), "test_end": str(test_index[-1].date()),
        "train_years": args.train_years, "n_seeds": len(seeds),
        "seed_sharpe": {"mean": seed_table["sharpe"].mean(), "std": seed_table["sharpe"].std(),
                        "min": seed_table["sharpe"].min(), "max": seed_table["sharpe"].max()},
        "seeds_beating_buy_and_hold_sharpe": int((seed_table["sharpe"] > table.loc[BH, "sharpe"]).sum()),
        "random_strategy_sharpe": {"mean": float(np.mean(random_sharpes)),
                                   "p5": float(np.percentile(random_sharpes, 5)),
                                   "p95": float(np.percentile(random_sharpes, 95))},
        "ensemble_vs_buy_and_hold_bootstrap": boot,
        "years_ensemble_beat_buy_and_hold": int((yearly[RL] > yearly[BH]).sum()),
        "n_years": len(yearly),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # --- Figures ---------------------------------------------------------------
    span = f"{test_index[0].year}–{test_index[-1].year}"
    costs_note = f"after {args.cost_bps:g} bp costs"
    curves = {name: (1 + bt["net"]).cumprod() for name, bt in bts.items()}
    plots.plot_equity(curves, [(1 + bt["net"]).cumprod() for bt in seed_bts.values()],
                      out / "equity_curves.png",
                      f"{args.ticker}, {span}, {costs_note}. Log scale. "
                      "Every day was traded by a model trained only on earlier years.")
    plots.plot_yearly(yearly, out / "yearly_returns.png", f"{args.ticker}, {costs_note}.")
    seed_pos = pd.DataFrame(wf["seed_positions"])
    plots.plot_seeds_and_positions(
        seed_table["sharpe"], {RL: table.loc[RL, "sharpe"], BH: table.loc[BH, "sharpe"]},
        (seed_pos > 0).mean(axis=1).rolling(21).mean().dropna(),
        (seed_pos < 0).mean(axis=1).rolling(21).mean().dropna(),
        out / "seeds_and_positions.png")

    # --- Print -----------------------------------------------------------------
    pd.set_option("display.width", 200)
    print("\n== Out-of-sample performance ==")
    print(table.round(3).to_string())
    print("\n== Individual seeds ==")
    print(seed_table[["sharpe", "cagr", "max_drawdown", "trades_per_year"]].round(3).to_string())
    print("\n== Sharpe by assumed cost (bps) ==")
    print(cost_table.round(3).to_string())
    print("\n== Yearly returns ==")
    print((yearly * 100).round(1).to_string())
    print("\n" + json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
