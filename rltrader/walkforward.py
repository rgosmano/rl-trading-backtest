"""Walk-forward evaluation.

For each test year Y the agent is trained from scratch on the `train_years`
before the validation year, early-stopped on year Y-1, and then traded on year
Y, which it has never seen. Stitching the test years together gives one long
out-of-sample track record in which every day was traded by a model fitted
only to earlier data.

    train (10y)              | val (1y) | test (1y)
    1995 ................2004 |   2005   |   2006
         1996 ................2005 |   2006   |   2007
              ...
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .train import TrainConfig, TrainedModel, greedy_positions, q_table, train_agent


@dataclass
class Fold:
    test_year: int
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def make_folds(ds: pd.DataFrame, first_test_year: int, last_test_year: int,
               train_years: int = 10, val_years: int = 1) -> list[Fold]:
    years = ds.index.year
    folds = []
    for y in range(first_test_year, last_test_year + 1):
        val_start = y - val_years
        train = ds[(years >= val_start - train_years) & (years < val_start)]
        val = ds[(years >= val_start) & (years < y)]
        test = ds[years == y]
        # The last row of a window is rewarded with the first return of the next
        # window. Drop it so no window ever touches the one after it.
        folds.append(Fold(y, train.iloc[:-1], val.iloc[:-1], test))
    return folds


def _split(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df.drop(columns="ret_next").to_numpy(), df["ret_next"].to_numpy()


def _train_job(args) -> tuple[int, int, TrainedModel, list[dict]]:
    fold, cfg, seed = args
    train_x, train_r = _split(fold.train)
    val_x, val_r = _split(fold.val)
    # A different random stream for every (year, seed) pair.
    model, log = train_agent(train_x, train_r, val_x, val_r, cfg, seed=fold.test_year * 1000 + seed)
    return fold.test_year, seed, model, log


def run_walkforward(folds: list[Fold], cfg: TrainConfig, seeds: list[int],
                    n_workers: int = 8) -> dict:
    """Train every (fold, seed) pair in parallel, then trade the test years in order.

    Returns positions for each individual seed and for the ensemble that
    averages the seeds' Q-values. Positions carry over from one test year to
    the next, exactly as a live strategy's would.
    """
    jobs = [(fold, cfg, seed) for fold in folds for seed in seeds]
    if n_workers > 1:
        with Pool(n_workers) as pool:
            results = pool.map(_train_job, jobs, chunksize=1)
    else:
        results = [_train_job(j) for j in jobs]

    models = {(year, seed): model for year, seed, model, _ in results}
    logs = {(year, seed): log for year, seed, _, log in results}

    seed_positions = {seed: [] for seed in seeds}
    ensemble_positions = []
    last = {seed: 0.0 for seed in seeds}
    last_ens = 0.0
    for fold in folds:
        test_x, _ = _split(fold.test)
        for seed in seeds:
            pos = greedy_positions(q_table([models[fold.test_year, seed]], test_x), last[seed])
            last[seed] = pos[-1]
            seed_positions[seed].append(pd.Series(pos, index=fold.test.index))
        ens = greedy_positions(
            q_table([models[fold.test_year, s] for s in seeds], test_x), last_ens)
        last_ens = ens[-1]
        ensemble_positions.append(pd.Series(ens, index=fold.test.index))

    return {
        "seed_positions": {s: pd.concat(p) for s, p in seed_positions.items()},
        "ensemble_positions": pd.concat(ensemble_positions),
        "logs": logs,
    }
