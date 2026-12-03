"""Version 2: one agent trained across 12 asset classes, traded as a portfolio.

The test years are split in two and the split is enforced here:

  development  2008-2016   every design decision was made looking only at these
  holdout      2017-2025   run once, after the design was frozen

Run:  python run_portfolio.py                       (development years -> results_v2_dev/)
      python run_portfolio.py --holdout             (holdout years     -> results_v2_holdout/)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rltrader import plots
from rltrader.backtest import TRADING_DAYS, bootstrap_sharpe_difference, metrics
from rltrader.fullinfo import FullInfoConfig
from rltrader.portfolio import (baseline_signals, make_panel_folds, portfolio_returns,
                                random_signals, run_panel_walkforward)
from rltrader.universe import TARGET_VOL, UNIVERSE, build_panel

RL = "RL agent (ensemble)"
LONG = "Long only, equal risk"
SMA = "SMA 50/200"
MOM = "12-month momentum"
DEV_YEARS = (2008, 2016)
HOLDOUT_YEARS = (2017, 2025)


def turnover(signals: dict[str, pd.Series]) -> float:
    """Average number of unit position changes per asset per year."""
    return float(np.mean([s.diff().abs().sum() / (len(s) / TRADING_DAYS) for s in signals.values()]))


def alpha_beta(strategy: pd.Series, benchmark: pd.Series) -> dict:
    """Regress strategy returns on benchmark returns.

    beta is how much of the benchmark the strategy holds on average. alpha is
    what is left after subtracting that exposure: the part of the return that
    simply owning the benchmark would not have produced. The t-statistic uses
    ordinary least-squares errors, which understate the uncertainty a little
    when volatility clusters.
    """
    x, y = benchmark.to_numpy(), strategy.to_numpy()
    beta = np.cov(x, y)[0, 1] / x.var(ddof=1)
    resid = y - beta * x
    alpha_daily = resid.mean()
    return {"beta": float(beta), "alpha_annual": float(alpha_daily * TRADING_DAYS),
            "alpha_t_stat": float(alpha_daily / (resid.std(ddof=2) / np.sqrt(len(y))))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true", help="run the locked 2017-2025 years")
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--cost-bps", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-margin", action="store_true", help="always act greedily (no decision margin)")
    ap.add_argument("--context", action="store_true", help="add asset-class / market / rank features")
    ap.add_argument("--long-flat", action="store_true", help="forbid short positions")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    first, last = HOLDOUT_YEARS if args.holdout else DEV_YEARS
    out = Path(args.out or ("results_v2_holdout" if args.holdout else "results_v2_dev"))
    out.mkdir(exist_ok=True)
    cost = args.cost_bps / 1e4
    cfg = FullInfoConfig(cost=cost, allow_short=not args.long_flat)
    seeds = list(range(args.seeds))

    panel = build_panel(UNIVERSE, signal_lag=args.lag, context=args.context)
    folds = make_panel_folds(panel, first, last)
    print(f"{'HOLDOUT' if args.holdout else 'development'} {first}-{last}: "
          f"{len(folds)} test years x {len(seeds)} seeds; assets per year: "
          + ", ".join(f"{f.test_year}:{len(f.test)}" for f in folds))

    t0 = time.time()
    wf = run_panel_walkforward(folds, cfg, seeds, n_workers=args.workers,
                               use_margin=not args.no_margin)
    print(f"trained in {time.time() - t0:.0f}s")

    index_by_ticker = {t: s.index for t, s in wf["ensemble"].items()}
    signals = {RL: wf["ensemble"], **baseline_signals(index_by_ticker, args.lag)}
    port, per_asset = {}, {}
    for name, sig in signals.items():
        port[name], per_asset[name] = portfolio_returns(sig, panel, cost)

    table = pd.DataFrame({name: metrics(net) for name, net in port.items()}).T
    table["trades_per_asset_year"] = [turnover(signals[name]) for name in table.index]
    spy = panel["SPY"].loc[port[RL].index, "ret_next"]
    table.loc["SPY buy and hold (unscaled)"] = {**metrics(spy), "trades_per_asset_year": 0.0}

    seed_port = {s: portfolio_returns(sig, panel, cost)[0] for s, sig in wf["seeds"].items()}
    seed_table = pd.DataFrame({s: metrics(net) for s, net in seed_port.items()}).T
    seed_table["trades_per_asset_year"] = [turnover(wf["seeds"][s]) for s in seed_table.index]
    seed_table.index.name = "seed"

    random_sharpes = [metrics(portfolio_returns(random_signals(index_by_ticker, s), panel, cost)[0])["sharpe"]
                      for s in range(200)]

    asset_table = pd.DataFrame({
        name: {t: metrics(per_asset[name][t].dropna())["sharpe"] for t in per_asset[name]}
        for name in (RL, LONG, MOM)})
    asset_table.index.name = "ticker"

    cost_table = pd.DataFrame({
        bps: {name: metrics(portfolio_returns(signals[name], panel, bps / 1e4)[0])["sharpe"]
              for name in signals} for bps in (0, 1, 2, 5, 10, 20)}).T
    cost_table.index.name = "cost_bps"

    yearly = pd.DataFrame({name: (1 + port[name]).groupby(port[name].index.year).prod() - 1
                           for name in (RL, LONG)})
    yearly.index.name = "year"

    zero = pd.Series(0.0, index=port[RL].index)
    summary = {
        "period": "holdout" if args.holdout else "development",
        "test_start": str(port[RL].index[0].date()), "test_end": str(port[RL].index[-1].date()),
        "signal_lag_days": args.lag, "cost_bps": args.cost_bps, "n_seeds": len(seeds),
        "universe": UNIVERSE,
        "context_features": args.context,
        "allow_short": not args.long_flat,
        "decision_margin_by_year": wf["ensemble_margins"] if not args.no_margin else None,
        "seed_sharpe": {"mean": seed_table["sharpe"].mean(), "std": seed_table["sharpe"].std(),
                        "min": seed_table["sharpe"].min(), "max": seed_table["sharpe"].max()},
        "seeds_beating_long_only": int((seed_table["sharpe"] > table.loc[LONG, "sharpe"]).sum()),
        "random_strategy_sharpe": {"mean": float(np.mean(random_sharpes)),
                                   "p5": float(np.percentile(random_sharpes, 5)),
                                   "p95": float(np.percentile(random_sharpes, 95))},
        "rl_sharpe_vs_zero_bootstrap": bootstrap_sharpe_difference(port[RL], zero),
        "rl_vs_long_only_bootstrap": bootstrap_sharpe_difference(port[RL], port[LONG]),
        "rl_vs_momentum_bootstrap": bootstrap_sharpe_difference(port[RL], port[MOM]),
        "correlation_rl_vs_long_only": float(port[RL].corr(port[LONG])),
        "rl_alpha_vs_long_only": alpha_beta(port[RL], port[LONG]),
        "years_rl_positive": int((yearly[RL] > 0).sum()),
        "years_rl_beat_long_only": int((yearly[RL] > yearly[LONG]).sum()),
        "n_years": len(yearly),
    }

    table.to_csv(out / "metrics.csv")
    seed_table.to_csv(out / "seed_metrics.csv")
    asset_table.to_csv(out / "per_asset_sharpe.csv")
    cost_table.to_csv(out / "cost_sensitivity.csv")
    yearly.to_csv(out / "yearly_returns.csv")
    pd.DataFrame(port).to_csv(out / "daily_net_returns.csv")
    pd.DataFrame(wf["ensemble"]).to_csv(out / "positions.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # Figures. Strategies run at different volatilities, so for the picture each is
    # rescaled to 10% a year. That rescaling uses the whole period and is for display
    # only; Sharpe ratios in the tables are unaffected by it.
    def rescale(net: pd.Series) -> pd.Series:
        return (1 + net * TARGET_VOL / (net.std() * np.sqrt(TRADING_DAYS))).cumprod()

    span = f"{first}–{last}"
    label = "Holdout years" if args.holdout else "Development years"
    plots.plot_equity({name: rescale(net) for name, net in port.items()},
                      [rescale(net) for net in seed_port.values()], out / "equity_curves.png",
                      f"{label} {span}. 12 ETFs, returns over cash, after {args.cost_bps:g} bp costs. "
                      "Each line rescaled to 10% volatility.",
                      title="Growth of $1 above cash, out of sample")
    plots.plot_yearly(yearly, out / "yearly_returns.png",
                      f"{label}. Return above cash, after costs, at each strategy's own volatility.")
    ens = pd.DataFrame(wf["ensemble"])
    active = ens.notna().sum(axis=1)
    plots.plot_seeds_and_positions(
        seed_table["sharpe"], {RL: table.loc[RL, "sharpe"], LONG: table.loc[LONG, "sharpe"]},
        ((ens > 0).sum(axis=1) / active).rolling(21).mean().dropna(),
        ((ens < 0).sum(axis=1) / active).rolling(21).mean().dropna(),
        out / "seeds_and_positions.png", unit="assets", right_title="What the ensemble held")

    pd.set_option("display.width", 220)
    print("\n== Portfolio, out of sample ==")
    print(table.round(3).to_string())
    print("\n== Individual seeds ==")
    print(seed_table[["sharpe", "cagr", "max_drawdown", "trades_per_asset_year"]].round(3).to_string())
    print("\n== Sharpe by asset ==")
    print(asset_table.round(2).to_string())
    print("\n== Sharpe by assumed cost (bps) ==")
    print(cost_table.round(3).to_string())
    print("\n== Yearly returns (%) ==")
    print((yearly * 100).round(1).to_string())
    print("\n" + json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
