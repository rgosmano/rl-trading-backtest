"""Synthetic-market check for the version 2 learner (full-information updates, pooled assets).

Three kinds of simulated market, as in sanity_check.py:
  strong signal   r[t+1] = 0.20 * r[t] + noise
  weak signal     r[t+1] = 0.05 * r[t] + noise    (closer to anything real)
  no signal       independent returns

and three learners:
  v1, 1 asset     the original DQN with exploration and replay
  v2, 1 asset     full-information updates on the same single asset
  v2, 10 assets   full-information updates on ten simulated assets pooled

The number reported is the average per-asset Sharpe ratio on unseen data, so
the pooled learner gets no credit for diversification, only for learning better.

Run:  python sanity_check_v2.py      (about a minute on 16 cores)
"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

import sanity_check as sc
from rltrader.backtest import metrics
from rltrader.features import build_dataset
from rltrader.fullinfo import FullInfoConfig, Segment, train_fullinfo
from rltrader.train import TrainConfig, greedy_positions, net_returns, q_table, train_agent

COST = 0.0002
TRAIN = slice(0, sc.TRAIN - 1)
VAL = slice(sc.TRAIN, sc.TRAIN + sc.VAL - 1)
TEST = slice(sc.TRAIN + sc.VAL, None)
MARKETS = {"strong signal": 0.20, "weak signal": 0.05, "no signal": 0.0}
LEARNERS = {"v1, 1 asset": ("v1", 1), "v2, 1 asset": ("v2", 1), "v2, 10 assets": ("v2", 10)}


def world(phi: float, seed: int):
    close = sc.simulate(phi, seed=seed)
    ds = build_dataset(close, signal_lag=0)
    today = close.pct_change().reindex(ds.index).to_numpy()
    return ds.drop(columns="ret_next").to_numpy(), ds["ret_next"].to_numpy(), today


def segment(x, r, window) -> Segment:
    return Segment(x[window], r[window], np.full(len(r[window]), COST))


def job(args) -> dict:
    learner, market, world_set, seed = args
    kind, n_assets = LEARNERS[learner]
    phi = MARKETS[market]
    worlds = [world(phi, world_set * 100 + k) for k in range(n_assets)]
    if kind == "v1":
        x, r, _ = worlds[0]
        model, _ = train_agent(x[TRAIN], r[TRAIN], x[VAL], r[VAL], TrainConfig(cost=COST), seed)
    else:
        model, _ = train_fullinfo([segment(x, r, TRAIN) for x, r, _ in worlds],
                                  [segment(x, r, VAL) for x, r, _ in worlds],
                                  FullInfoConfig(cost=COST), seed)
    sharpes, oracle = [], []
    for x, r, today in worlds:
        pos = greedy_positions(q_table([model], x[TEST]))
        sharpes.append(metrics(pd.Series(net_returns(pos, r[TEST], COST)))["sharpe"])
        told = np.sign(phi * today[TEST])  # a trader who is told the rule (and ignores costs)
        oracle.append(metrics(pd.Series(net_returns(told, r[TEST], COST)))["sharpe"])
    return {"learner": learner, "market": market, "sharpe": np.mean(sharpes), "oracle": np.mean(oracle)}


if __name__ == "__main__":
    jobs = [(l, m, w, s) for l in LEARNERS for m in MARKETS for w in (11, 22, 33) for s in (0, 1)]
    with Pool(16) as pool:
        res = pd.DataFrame(pool.map(job, jobs, chunksize=1))
    table = res.pivot_table(index="learner", columns="market", values="sharpe")
    table = table.reindex(index=list(LEARNERS), columns=list(MARKETS))
    table.loc["told the rule"] = res.groupby("market")["oracle"].mean().reindex(list(MARKETS))
    print(table.round(2).to_string())
    table.round(3).to_csv("results/sanity_check_v2.csv")
