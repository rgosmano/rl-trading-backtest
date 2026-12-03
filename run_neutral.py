"""Version 3: the same agent, made market-neutral. Does it have any skill at all?

The agent is paid only for an asset's return relative to the average of the
12 (see rltrader/neutral.py), and the positions it ends up holding are long
some assets and short others in balance. Being long everything earns zero, so
a positive Sharpe ratio here cannot come from market exposure.

  development  2008-2016   design decisions (only one design was tried)
  second look  2017-2025   these years were used once already, for version 2

Run:  python run_neutral.py                (development years -> results_v3_dev/)
      python run_neutral.py --holdout      (2017-2025         -> results_v3_holdout/)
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
from rltrader.neutral import cross_sectional_momentum, neutralise, relative_panel
from rltrader.portfolio import (baseline_signals, make_panel_folds, portfolio_returns,
                                random_signals, run_panel_walkforward)
from rltrader.universe import TARGET_VOL, UNIVERSE, build_panel
from run_portfolio import DEV_YEARS, HOLDOUT_YEARS, alpha_beta

RL = "RL agent, market-neutral"
XSMOM = "Cross-sectional momentum"
LONG = "Long only, equal risk"


def gross_turnover(signals: dict[str, pd.Series]) -> float:
    """Average change in held position per asset per year (positions are fractional here)."""
    return float(np.mean([s.diff().abs().sum() / (len(s) / TRADING_DAYS) for s in signals.values()]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true", help="run 2017-2025")
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--cost-bps", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    first, last = HOLDOUT_YEARS if args.holdout else DEV_YEARS
    out = Path(args.out or ("results_v3_holdout" if args.holdout else "results_v3_dev"))
    out.mkdir(exist_ok=True)
    cost = args.cost_bps / 1e4
    cfg = FullInfoConfig(cost=cost)   # identical learner settings to version 2
    seeds = list(range(args.seeds))

    panel = relative_panel(build_panel(UNIVERSE, signal_lag=args.lag))
    folds = make_panel_folds(panel, first, last)
    print(f"{'2017-2025' if args.holdout else 'development'} {first}-{last}: "
          f"{len(folds)} test years x {len(seeds)} seeds")

    t0 = time.time()
    wf = run_panel_walkforward(folds, cfg, seeds, n_workers=args.workers)
    print(f"trained in {time.time() - t0:.0f}s")

    index_by_ticker = {t: s.index for t, s in wf["ensemble"].items()}
    signals = {
        RL: neutralise(wf["ensemble"]),
        XSMOM: neutralise(cross_sectional_momentum(panel, index_by_ticker)),
        LONG: baseline_signals(index_by_ticker, args.lag)[LONG],   # not neutral; for reference
    }
    port = {name: portfolio_returns(sig, panel, cost)[0] for name, sig in signals.items()}
    table = pd.DataFrame({name: metrics(net) for name, net in port.items()}).T
    table["turnover_per_asset_year"] = [gross_turnover(signals[name]) for name in table.index]

    seed_port = {s: portfolio_returns(neutralise(sig), panel, cost)[0] for s, sig in wf["seeds"].items()}
    seed_table = pd.DataFrame({s: metrics(net) for s, net in seed_port.items()}).T
    seed_table.index.name = "seed"

    random_sharpes = [
        metrics(portfolio_returns(neutralise(random_signals(index_by_ticker, s)), panel, cost)[0])["sharpe"]
        for s in range(200)]

    cost_table = pd.DataFrame({
        bps: {name: metrics(portfolio_returns(signals[name], panel, bps / 1e4)[0])["sharpe"]
              for name in (RL, XSMOM)} for bps in (0, 1, 2, 5, 10)}).T
    cost_table.index.name = "cost_bps"

    yearly = pd.DataFrame({name: (1 + port[name]).groupby(port[name].index.year).prod() - 1
                           for name in (RL, XSMOM)})
    yearly.index.name = "year"

    zero = pd.Series(0.0, index=port[RL].index)
    summary = {
        "period": "2017-2025 (second look)" if args.holdout else "development",
        "test_start": str(port[RL].index[0].date()), "test_end": str(port[RL].index[-1].date()),
        "cost_bps": args.cost_bps, "n_seeds": len(seeds),
        "decision_margin_by_year": wf["ensemble_margins"],
        "seed_sharpe": {"mean": seed_table["sharpe"].mean(), "std": seed_table["sharpe"].std(),
                        "min": seed_table["sharpe"].min(), "max": seed_table["sharpe"].max()},
        "seeds_with_positive_sharpe": int((seed_table["sharpe"] > 0).sum()),
        "random_neutral_sharpe": {"mean": float(np.mean(random_sharpes)),
                                  "p5": float(np.percentile(random_sharpes, 5)),
                                  "p95": float(np.percentile(random_sharpes, 95))},
        "share_of_random_strategies_beaten": float((np.array(random_sharpes) < table.loc[RL, "sharpe"]).mean()),
        "rl_sharpe_vs_zero_bootstrap": bootstrap_sharpe_difference(port[RL], zero),
        "momentum_sharpe_vs_zero_bootstrap": bootstrap_sharpe_difference(port[XSMOM], zero),
        "rl_vs_long_only": alpha_beta(port[RL], port[LONG]),
        "correlation_rl_vs_long_only": float(port[RL].corr(port[LONG])),
        "correlation_rl_vs_momentum": float(port[RL].corr(port[XSMOM])),
        "years_rl_positive": int((yearly[RL] > 0).sum()), "n_years": len(yearly),
    }

    table.to_csv(out / "metrics.csv")
    seed_table.to_csv(out / "seed_metrics.csv")
    cost_table.to_csv(out / "cost_sensitivity.csv")
    yearly.to_csv(out / "yearly_returns.csv")
    pd.DataFrame(port).to_csv(out / "daily_net_returns.csv")
    pd.DataFrame(signals[RL]).to_csv(out / "positions.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    def rescale(net: pd.Series) -> pd.Series:
        return (1 + net * TARGET_VOL / (net.std() * np.sqrt(TRADING_DAYS))).cumprod()

    span = f"{first}–{last}"
    plots.plot_equity({name: rescale(net) for name, net in port.items()},
                      [rescale(net) for net in seed_port.values()], out / "equity_curves.png",
                      f"{span}, after {args.cost_bps:g} bp costs, each line rescaled to 10% volatility. "
                      "Long-only shown for reference; it is not neutral.",
                      title="Market-neutral agent: growth of $1 above cash")
    plots.plot_yearly(yearly, out / "yearly_returns.png",
                      f"{span}. Market-neutral portfolios, after costs, at their own volatility.")
    raw = pd.DataFrame(wf["ensemble"])
    active = raw.notna().sum(axis=1)
    plots.plot_seeds_and_positions(
        seed_table["sharpe"], {RL: table.loc[RL, "sharpe"], XSMOM: table.loc[XSMOM, "sharpe"]},
        ((raw > 0).sum(axis=1) / active).rolling(21).mean().dropna(),
        ((raw < 0).sum(axis=1) / active).rolling(21).mean().dropna(),
        out / "seeds_and_positions.png", unit="assets",
        right_title="The agent's views, before balancing")

    pd.set_option("display.width", 220)
    print("\n== Portfolio, out of sample ==")
    print(table.round(3).to_string())
    print("\n== Sharpe by assumed cost (bps) ==")
    print(cost_table.round(3).to_string())
    print("\n== Yearly returns (%) ==")
    print((yearly * 100).round(1).to_string())
    print("\n" + json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
