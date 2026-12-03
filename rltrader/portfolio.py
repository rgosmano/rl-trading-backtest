"""Walk-forward evaluation for the multi-asset agent, and portfolio accounting.

Same scheme as walkforward.py (train 10 years, early-stop on 1, trade the
next), except that one network is trained on all assets pooled together and
then trades each asset separately. The portfolio splits capital equally among
the assets that are active on a given day.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .backtest import sma_crossover, time_series_momentum
from .data import load_prices
from .env import step_reward
from .fullinfo import FullInfoConfig, Segment, train_fullinfo
from .train import TrainedModel, greedy_positions, net_returns, q_table
from .universe import feature_matrix

MIN_TRAIN_DAYS = 252  # an asset is only traded once the model has seen a year of it
# Candidate decision margins, in Q units (percent of capital). 0 means "always act greedily".
MARGINS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def pick_margin(models: list[TrainedModel], fold: "PanelFold", cost: float,
                margins: tuple[float, ...] = MARGINS, allowed: np.ndarray | None = None) -> float:
    """The margin that would have earned most on this fold's validation year.

    Chosen separately for every test year from data that precedes it, so the
    test year plays no part in the choice.
    """
    segs = [to_segment(df, cost) for df in fold.val.values()]
    qtabs = [q_table(models, s.x) for s in segs]
    scores = [np.mean([net_returns(greedy_positions(q, 0.0, m, allowed), s.ret, s.cost).sum()
                       for q, s in zip(qtabs, segs)]) for m in margins]
    return margins[int(np.argmax(scores))]


@dataclass
class PanelFold:
    test_year: int
    train: dict[str, pd.DataFrame]
    val: dict[str, pd.DataFrame]
    test: dict[str, pd.DataFrame]


def make_panel_folds(panel: dict[str, pd.DataFrame], first_test_year: int, last_test_year: int,
                     train_years: int = 10, val_years: int = 1) -> list[PanelFold]:
    folds = []
    for y in range(first_test_year, last_test_year + 1):
        val_start = y - val_years
        fold = PanelFold(y, {}, {}, {})
        for ticker, df in panel.items():
            years = df.index.year
            # Drop each window's last day: its reward reaches into the next window.
            train = df[(years >= val_start - train_years) & (years < val_start)].iloc[:-1]
            val = df[(years >= val_start) & (years < y)].iloc[:-1]
            test = df[years == y]
            if len(train) >= MIN_TRAIN_DAYS and len(val) > 1 and len(test) > 0:
                fold.train[ticker], fold.val[ticker], fold.test[ticker] = train, val, test
        folds.append(fold)
    return folds


def to_segment(df: pd.DataFrame, cost: float) -> Segment:
    """What the learner sees: returns and costs per unit of *signal*, i.e. already volatility-scaled."""
    w = df["weight"].to_numpy()
    # A market-neutral panel (neutral.py) carries the return relative to the
    # other assets; if it is there, that is what the agent is paid.
    ret = df["rel_ret"].to_numpy() if "rel_ret" in df else w * df["ret_next"].to_numpy()
    return Segment(feature_matrix(df), ret, cost * w)


def _train_job(args) -> tuple[int, int, TrainedModel]:
    fold, cfg, seed = args
    train = [to_segment(df, cfg.cost) for df in fold.train.values()]
    val = [to_segment(df, cfg.cost) for df in fold.val.values()]
    model, _ = train_fullinfo(train, val, cfg, seed=fold.test_year * 1000 + seed)
    return fold.test_year, seed, model


def train_fold_ensemble(fold: PanelFold, cfg: FullInfoConfig, seeds: list[int],
                        n_workers: int = 16) -> tuple[list[TrainedModel], float]:
    """The models and decision margin for one test year, exactly as the walk-forward builds them."""
    jobs = [(fold, cfg, seed) for seed in seeds]
    if n_workers > 1:
        with Pool(n_workers) as pool:
            results = pool.map(_train_job, jobs, chunksize=1)
    else:
        results = [_train_job(j) for j in jobs]
    models = [model for _, _, model in results]
    return models, pick_margin(models, fold, cfg.cost, allowed=cfg.allowed)


def run_panel_walkforward(folds: list[PanelFold], cfg: FullInfoConfig, seeds: list[int],
                          n_workers: int = 16, use_margin: bool = True) -> dict:
    """Returns {ticker: positions} for the seed ensemble and for each seed on its own."""
    jobs = [(fold, cfg, seed) for fold in folds for seed in seeds]
    if n_workers > 1:
        with Pool(n_workers) as pool:
            results = pool.map(_train_job, jobs, chunksize=1)
    else:
        results = [_train_job(j) for j in jobs]
    models = {(year, seed): model for year, seed, model in results}

    def trade(model_sets: dict[int, list[TrainedModel]]):
        pieces: dict[str, list[pd.Series]] = {}
        last: dict[str, float] = {}
        margins = {}
        for fold in folds:
            members = model_sets[fold.test_year]
            margin = pick_margin(members, fold, cfg.cost, allowed=cfg.allowed) if use_margin else 0.0
            margins[fold.test_year] = margin
            for ticker, df in fold.test.items():
                qtab = q_table(members, feature_matrix(df))
                pos = greedy_positions(qtab, last.get(ticker, 0.0), margin, cfg.allowed)  # carry the position over
                last[ticker] = pos[-1]
                pieces.setdefault(ticker, []).append(pd.Series(pos, index=df.index))
        return {t: pd.concat(p) for t, p in pieces.items()}, margins

    years = [f.test_year for f in folds]
    ensemble, margins = trade({y: [models[y, s] for s in seeds] for y in years})
    return {
        "ensemble": ensemble,
        "ensemble_margins": margins,
        "seeds": {s: trade({y: [models[y, s]] for y in years})[0] for s in seeds},
    }


# --- Accounting ---------------------------------------------------------------

def asset_returns(signal: pd.Series, df: pd.DataFrame, cost: float) -> pd.Series:
    """Net excess return of one asset. The holding is signal * volatility weight,
    and costs are charged on every change in that holding, including resizing."""
    df = df.loc[signal.index]
    holding = signal * df["weight"]
    return step_reward(holding, holding.shift(1).fillna(0.0), df["ret_next"], cost)


def portfolio_returns(signals: dict[str, pd.Series], panel: dict[str, pd.DataFrame],
                      cost: float) -> tuple[pd.Series, pd.DataFrame]:
    """Equal capital to every asset active that day. Returns (portfolio, per-asset)."""
    per_asset = pd.DataFrame({t: asset_returns(s, panel[t], cost) for t, s in signals.items()})
    return per_asset.mean(axis=1), per_asset


# --- Baselines on the same universe, sizing and costs -------------------------

def baseline_signals(index_by_ticker: dict[str, pd.Index], lag: int = 1) -> dict[str, dict[str, pd.Series]]:
    out = {"Long only, equal risk": {}, "SMA 50/200": {}, "12-month momentum": {}}
    for ticker, idx in index_by_ticker.items():
        close = load_prices(ticker)
        out["Long only, equal risk"][ticker] = pd.Series(1.0, index=idx)
        out["SMA 50/200"][ticker] = sma_crossover(close, lag).reindex(idx)
        out["12-month momentum"][ticker] = time_series_momentum(close, lag).reindex(idx)
    return out


def random_signals(index_by_ticker: dict[str, pd.Index], seed: int,
                   switch_prob: float = 0.05) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    out = {}
    for ticker, idx in index_by_ticker.items():
        switch = rng.random(len(idx)) < switch_prob
        switch[0] = True
        draws = rng.choice([-1.0, 0.0, 1.0], size=len(idx))
        out[ticker] = pd.Series(np.where(switch, draws, np.nan), index=idx).ffill()
    return out
