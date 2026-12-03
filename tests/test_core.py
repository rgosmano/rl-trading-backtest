"""Correctness tests. Run with:  python -m unittest discover -s tests -v

These cover the places where a silent bug would produce a wrong (usually
too-good) backtest: gradients, lookahead in features, and P&L accounting.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rltrader.agent import DQNAgent, DQNConfig
from rltrader.backtest import backtest, buy_and_hold, metrics, sma_crossover, time_series_momentum
from rltrader.env import POSITIONS, REWARD_SCALE, TradingEnv
from rltrader.features import build_dataset, make_features
from rltrader.nn import MLP
from rltrader.train import greedy_positions, net_returns
from rltrader.walkforward import make_folds


def fake_prices(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))), index=idx, name="close")


class TestNetwork(unittest.TestCase):
    def test_backprop_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        net = MLP([5, 8, 8, 3], rng)
        # Biases start at exactly 0. If every unit feeding a ReLU is off, its
        # input is exactly 0, the one point where the derivative is undefined
        # and a finite difference disagrees with any analytic answer. Random
        # biases keep the check away from that kink.
        for b in net.b:
            b[...] = rng.normal(size=b.shape)
        x, y = rng.normal(size=(7, 5)), rng.normal(size=(7, 3))

        def loss():
            return 0.5 * ((net.forward(x) - y) ** 2).sum()

        out = net.forward(x, cache=True)
        grads = net.backward(out - y)
        h = 1e-6
        for p, g in zip(net.params, grads):
            numeric = np.zeros_like(p)
            for i in np.ndindex(p.shape):
                old = p[i]
                p[i] = old + h
                up = loss()
                p[i] = old - h
                down = loss()
                p[i] = old
                numeric[i] = (up - down) / (2 * h)
            np.testing.assert_allclose(g, numeric, rtol=1e-4, atol=1e-6)

    def test_dqn_update_reduces_td_error_on_fixed_batch(self):
        rng = np.random.default_rng(1)
        agent = DQNAgent(4, 3, DQNConfig(lr=1e-2), seed=0)
        batch = (rng.normal(size=(64, 4)), rng.integers(0, 3, 64),
                 rng.normal(size=64), rng.normal(size=(64, 4)))
        first = agent.update(batch)
        for _ in range(300):
            last = agent.update(batch)
        self.assertLess(last, 0.2 * first)


class TestNoLookahead(unittest.TestCase):
    def test_features_do_not_change_when_future_is_removed(self):
        close = fake_prices()
        full = make_features(close)
        for cut in (600, 900, 1499):
            truncated = make_features(close.iloc[: cut + 1])
            pd.testing.assert_series_equal(full.iloc[cut], truncated.iloc[cut])

    def test_features_do_not_change_when_future_is_altered(self):
        close = fake_prices()
        ds = build_dataset(close, signal_lag=1)
        day = ds.index[500]
        shocked = close.copy()
        shocked.loc[shocked.index >= day] *= 1.5  # change today and everything after
        ds_shocked = build_dataset(shocked, signal_lag=1)
        # With a one-day lag, today's features must not see today's close.
        pd.testing.assert_series_equal(
            ds.loc[day].drop("ret_next"), ds_shocked.loc[day].drop("ret_next"))

    def test_ret_next_is_tomorrows_return(self):
        close = fake_prices()
        ds = build_dataset(close)
        day = ds.index[100]
        nxt = close.index[close.index.get_loc(day) + 1]
        self.assertAlmostEqual(ds.loc[day, "ret_next"], close[nxt] / close[day] - 1.0)

    def test_baseline_signals_respect_lag(self):
        close = fake_prices()
        day = close.index[800]
        shocked = close.copy()
        shocked.loc[shocked.index >= day] *= 3.0
        for rule in (sma_crossover, time_series_momentum):
            self.assertEqual(rule(close)[day], rule(shocked)[day])

    def test_folds_do_not_overlap_and_are_ordered(self):
        ds = build_dataset(fake_prices(4000))
        for f in make_folds(ds, 2010, 2014, train_years=5, val_years=1):
            self.assertLess(f.train.index[-1], f.val.index[0])
            self.assertLess(f.val.index[-1], f.test.index[0])
            self.assertTrue((f.test.index.year == f.test_year).all())
            # Purged: the last training return must not reach into validation.
            self.assertLess(f.train.index[-1], ds.index[ds.index < f.val.index[0]][-1])


class TestAccounting(unittest.TestCase):
    def test_env_reward(self):
        feats = np.zeros((10, 2))
        rets = np.linspace(-0.02, 0.02, 10)
        env = TradingEnv(feats, rets, cost=0.001, episode_len=10, n_envs=1, seed=0)
        env.reset()
        env.t[:] = 3
        env.pos[:] = 0.0
        _, r, _ = env.step(np.array([2]))  # flat -> long
        self.assertAlmostEqual(r[0], REWARD_SCALE * (rets[3] - 0.001))
        _, r, _ = env.step(np.array([0]))  # long -> short costs two units
        self.assertAlmostEqual(r[0], REWARD_SCALE * (-rets[4] - 0.002))
        _, r, _ = env.step(np.array([0]))  # staying short costs nothing
        self.assertAlmostEqual(r[0], REWARD_SCALE * (-rets[5]))

    def test_env_observation_contains_position(self):
        env = TradingEnv(np.ones((50, 3)), np.zeros(50), 0.0, episode_len=20, n_envs=4, seed=0)
        env.reset()
        obs, _, _ = env.step(np.array([0, 1, 2, 2]))
        np.testing.assert_array_equal(obs[:, -1], POSITIONS[[0, 1, 2, 2]])

    def test_buy_and_hold_backtest(self):
        close = fake_prices()
        ds = build_dataset(close)
        bt = backtest(buy_and_hold(close), ds["ret_next"], cost=0.001)
        expected = ds["ret_next"].copy()
        expected.iloc[0] -= 0.001  # pays once to get in
        np.testing.assert_allclose(bt["net"].to_numpy(), expected.to_numpy())

    def test_backtest_agrees_with_training_accounting(self):
        rng = np.random.default_rng(0)
        rets = rng.normal(0, 0.01, 300)
        pos = rng.choice(POSITIONS, 300)
        idx = pd.bdate_range("2010-01-01", periods=300)
        bt = backtest(pd.Series(pos, index=idx), pd.Series(rets, index=idx), cost=0.0005)
        np.testing.assert_allclose(bt["net"].to_numpy(), net_returns(pos, rets, 0.0005))

    def test_metrics_on_known_series(self):
        net = pd.Series([0.01, -0.01] * 126)
        m = metrics(net)
        self.assertAlmostEqual(m["ann_vol"], net.std() * np.sqrt(252))
        self.assertAlmostEqual(m["sharpe"], 0.0)
        # Up 10%, down 50%, up 20%: the worst peak-to-trough loss is the 50%.
        self.assertAlmostEqual(metrics(pd.Series([0.1, -0.5, 0.2]))["max_drawdown"], -0.5)
        up = metrics(pd.Series([0.001] * 252))
        self.assertAlmostEqual(up["cagr"], 1.001 ** 252 - 1)
        self.assertEqual(up["max_drawdown"], 0.0)

    def test_greedy_walk_depends_on_held_position(self):
        # Q says: if flat go long, if long stay long, if short go flat.
        q = np.zeros((3, 3, 3))
        q[:, 0, 1] = 1  # short -> flat
        q[:, 1, 2] = 1  # flat  -> long
        q[:, 2, 2] = 1  # long  -> long
        np.testing.assert_array_equal(greedy_positions(q, start_pos=-1.0), [0.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
