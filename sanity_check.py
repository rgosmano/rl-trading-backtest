"""Does the agent work at all? Test it on fake markets where the right answer is known.

Before trusting any result on real prices, run the exact same code on:

  1. A market WITH a planted signal: returns follow r[t+1] = phi * r[t] + noise,
     so yesterday's return predicts today's. A working agent should find this
     and get close to the "oracle" that is told the rule.

  2. A market with NO signal: returns are independent coin flips with zero
     mean. Nothing can be learned. A working pipeline should show a Sharpe
     ratio near zero here. A clearly positive one would mean the backtest leaks
     future information.

Run:  python sanity_check.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from rltrader.backtest import metrics
from rltrader.features import build_dataset
from rltrader.train import TrainConfig, greedy_positions, net_returns, q_table, train_agent

N_DAYS = 7000
TRAIN, VAL = 2520, 252
DAILY_VOL = 0.01
PHI = 0.2
SEEDS = [0, 1, 2]


def simulate(phi: float, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, DAILY_VOL, N_DAYS)
    r = np.zeros(N_DAYS)
    for t in range(1, N_DAYS):
        r[t] = phi * r[t - 1] + noise[t]
    index = pd.bdate_range("1990-01-01", periods=N_DAYS)
    return pd.Series(100.0 * np.cumprod(1.0 + r), index=index, name="close")


def run_world(name: str, phi: float, cfg: TrainConfig) -> list[dict]:
    close = simulate(phi, seed=123)
    # signal_lag=0: the planted signal lives in the most recent return, so the
    # agent must be allowed to see it. (Real-data runs use the stricter lag of 1.)
    ds = build_dataset(close, signal_lag=0)
    x, r = ds.drop(columns="ret_next").to_numpy(), ds["ret_next"].to_numpy()
    train = slice(0, TRAIN - 1)
    val = slice(TRAIN, TRAIN + VAL - 1)
    test = slice(TRAIN + VAL, len(ds))

    rows = []
    for seed in SEEDS:
        t0 = time.time()
        model, _ = train_agent(x[train], r[train], x[val], r[val], cfg, seed)
        pos = greedy_positions(q_table([model], x[test]))
        rows.append({"world": name, "strategy": f"agent seed {seed}",
                     "seconds": round(time.time() - t0, 1),
                     **metrics(pd.Series(net_returns(pos, r[test], cfg.cost)), pd.Series(pos))})

    # Oracle: knows the rule. Hold the sign of the expected next return.
    today_ret = close.pct_change().reindex(ds.index).to_numpy()[test]
    oracle = np.sign(phi * today_ret)
    rows.append({"world": name, "strategy": "oracle (told the rule)",
                 **metrics(pd.Series(net_returns(oracle, r[test], cfg.cost)), pd.Series(oracle))})
    rows.append({"world": name, "strategy": "buy and hold",
                 **metrics(pd.Series(net_returns(np.ones(len(r[test])), r[test], cfg.cost)))})
    return rows


if __name__ == "__main__":
    cfg = TrainConfig()
    rows = run_world(f"signal (phi={PHI})", PHI, cfg) + run_world("pure noise", 0.0, cfg)
    table = pd.DataFrame(rows).set_index(["world", "strategy"])
    cols = ["sharpe", "cagr", "max_drawdown", "trades_per_year", "seconds"]
    pd.set_option("display.width", 200)
    print(table[cols].round(3).to_string())
    test_years = (N_DAYS - TRAIN - VAL - 252) / 252
    print(f"\nTest length is about {test_years:.0f} years, so a Sharpe ratio measured here has a "
          f"standard error of roughly {1 / np.sqrt(test_years):.2f}.")
