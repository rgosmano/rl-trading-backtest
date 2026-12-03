"""Choose hyperparameters on fake markets, so the real test data is never used for tuning.

Each variant is trained on several simulated markets with a planted signal
(phi=0.2) and several with none (phi=0). A good setting scores high on the
first and near zero on the second.

Run:  python tune_on_synthetic.py      (about 2 minutes on 16 cores)
"""

from __future__ import annotations

from multiprocessing import Pool

import pandas as pd

import sanity_check as sc
from rltrader.agent import DQNConfig
from rltrader.backtest import metrics
from rltrader.features import build_dataset
from rltrader.train import TrainConfig, greedy_positions, net_returns, q_table, train_agent

VARIANTS = {
    "64x64 (first attempt)": dict(hidden=(64, 64)),
    "64x64, lr 2e-4": dict(hidden=(64, 64), lr=2e-4),
    "32x32": dict(hidden=(32, 32)),
    "16x16": dict(hidden=(16, 16)),
    "16 (chosen)": dict(hidden=(16,)),
    "8": dict(hidden=(8,)),
    "16, gamma 0.5": dict(hidden=(16,), gamma=0.5),
    "16, gamma 0.97": dict(hidden=(16,), gamma=0.97),
}
WORLDS = (11, 22, 33)
SEEDS = (0, 1, 2)


def job(args) -> dict:
    name, kwargs, world, seed, phi = args
    ds = build_dataset(sc.simulate(phi, seed=world), signal_lag=0)
    x, r = ds.drop(columns="ret_next").to_numpy(), ds["ret_next"].to_numpy()
    train = slice(0, sc.TRAIN - 1)
    val = slice(sc.TRAIN, sc.TRAIN + sc.VAL - 1)
    test = slice(sc.TRAIN + sc.VAL, len(ds))
    cfg = TrainConfig(dqn=DQNConfig(**kwargs))
    model, _ = train_agent(x[train], r[train], x[val], r[val], cfg, seed)
    pos = greedy_positions(q_table([model], x[test]))
    m = metrics(pd.Series(net_returns(pos, r[test], cfg.cost)), pd.Series(pos))
    return {"variant": name, "market": "signal" if phi else "noise",
            "sharpe": m["sharpe"], "trades_per_year": m["trades_per_year"]}


if __name__ == "__main__":
    jobs = [(name, kw, w, s, phi) for name, kw in VARIANTS.items()
            for w in WORLDS for s in SEEDS for phi in (sc.PHI, 0.0)]
    with Pool(16) as pool:
        res = pd.DataFrame(pool.map(job, jobs, chunksize=1))
    table = res.groupby(["variant", "market"])["sharpe"].agg(["mean", "std"]).unstack("market")
    table = table.reindex(list(VARIANTS))
    print(table.round(2).to_string())
    table.round(3).to_csv("results/tuning_on_synthetic.csv")
