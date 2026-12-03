"""Tests for the multi-asset version: sizing, excess returns, the full-information learner."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rltrader import universe
from rltrader.env import POSITIONS, REWARD_SCALE, TradingEnv
from rltrader.fullinfo import FullInfoConfig, Segment, _stack, train_fullinfo
from rltrader.portfolio import asset_returns, make_panel_folds, portfolio_returns, to_segment
from rltrader.train import greedy_positions, q_table


def fake_prices(n=3000, seed=0, vol=0.01):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, vol, n))), index=idx, name="close")


def fake_asset(close, cash_rate=0.0001, lag=1):
    cash = pd.Series(cash_rate, index=close.index)
    with mock.patch.object(universe, "load_prices", return_value=close):
        return universe.build_asset("FAKE", lag, cash)


class TestPanel(unittest.TestCase):
    def test_weight_and_features_ignore_today_and_the_future(self):
        close = fake_prices()
        df = fake_asset(close)
        day = df.index[700]
        shocked = close.copy()
        shocked.loc[shocked.index >= day] *= 1.4
        df2 = fake_asset(shocked)
        pd.testing.assert_series_equal(df.loc[day].drop("ret_next"), df2.loc[day].drop("ret_next"))

    def test_ret_next_is_return_minus_cash(self):
        close = fake_prices()
        df = fake_asset(close, cash_rate=0.0002)
        day = df.index[300]
        nxt = close.index[close.index.get_loc(day) + 1]
        self.assertAlmostEqual(df.loc[day, "ret_next"], close[nxt] / close[day] - 1 - 0.0002)

    def test_weight_targets_volatility_and_is_capped(self):
        quiet, wild = fake_asset(fake_prices(vol=0.001)), fake_asset(fake_prices(vol=0.03))
        self.assertTrue((quiet["weight"] == universe.MAX_LEVERAGE).all())
        scaled_vol = (wild["weight"] * wild["ret_next"]).std() * np.sqrt(252)
        self.assertAlmostEqual(scaled_vol, universe.TARGET_VOL, delta=0.02)

    def test_folds_are_ordered_and_new_assets_wait_a_year(self):
        old = fake_asset(fake_prices(4000))
        young = old[old.index.year >= 2011]  # listed later
        folds = make_panel_folds({"OLD": old, "YOUNG": young}, 2012, 2014, train_years=5)
        self.assertNotIn("YOUNG", folds[0].test)   # test 2012: no training history yet
        self.assertIn("YOUNG", folds[1].test)      # test 2013: trained on 2011
        for f in folds:
            for t in f.test:
                self.assertLess(f.train[t].index[-1], f.val[t].index[0])
                self.assertLess(f.val[t].index[-1], f.test[t].index[0])


class TestPortfolioAccounting(unittest.TestCase):
    def test_long_only_asset_return(self):
        df = fake_asset(fake_prices())
        net = asset_returns(pd.Series(1.0, index=df.index), df, cost=0.001)
        w = df["weight"]
        expected = w * df["ret_next"] - 0.001 * (w - w.shift(1).fillna(0.0)).abs()
        np.testing.assert_allclose(net.to_numpy(), expected.to_numpy())

    def test_portfolio_is_equal_weight_of_active_assets(self):
        a = fake_asset(fake_prices(seed=1))
        b = fake_asset(fake_prices(seed=2))
        b = b.iloc[500:]  # starts later
        signals = {"A": pd.Series(1.0, index=a.index), "B": pd.Series(-1.0, index=b.index)}
        port, per = portfolio_returns(signals, {"A": a, "B": b}, cost=0.0)
        early, late = a.index[100], a.index[1000]
        self.assertAlmostEqual(port[early], per.loc[early, "A"])
        self.assertAlmostEqual(port[late], 0.5 * (per.loc[late, "A"] + per.loc[late, "B"]))


class TestFullInfoLearner(unittest.TestCase):
    def test_counterfactual_rewards_match_the_environment(self):
        """The reward formula inside train_fullinfo must equal what TradingEnv pays."""
        rng = np.random.default_rng(0)
        ret, cost = rng.normal(0, 0.01, 50), 0.0007
        env = TradingEnv(np.zeros((50, 2)), ret, cost, episode_len=50, n_envs=1, seed=0)
        for held in POSITIONS:
            for a, new in enumerate(POSITIONS):
                env.reset()
                env.t[:], env.pos[:] = 10, held
                _, r, _ = env.step(np.array([a]))
                formula = REWARD_SCALE * (new * ret[10] - cost * abs(new - held))
                self.assertAlmostEqual(r[0], formula)

    def test_stack_never_links_two_assets(self):
        segs = [Segment(np.zeros((5, 2)), np.zeros(5), np.zeros(5)),
                Segment(np.ones((4, 2)), np.zeros(4), np.zeros(4))]
        _, _, _, starts = _stack(segs)
        np.testing.assert_array_equal(starts, [0, 1, 2, 3, 5, 6, 7])  # 4 and 8 have no successor

    def test_learns_an_obvious_signal_and_respects_costs(self):
        rng = np.random.default_rng(0)
        n = 3000
        signal = rng.normal(size=n)
        ret = 0.002 * signal + rng.normal(0, 0.002, n)   # feature 0 predicts the return
        x = np.column_stack([signal, rng.normal(size=n)])
        cfg = FullInfoConfig(epochs=8, updates_per_epoch=150)
        seg = lambda sl, c: Segment(x[sl], ret[sl], np.full(len(ret[sl]), c))
        model, _ = train_fullinfo([seg(slice(0, 2000), 0.0)], [seg(slice(2000, 2500), 0.0)], cfg, seed=0)
        pos = greedy_positions(q_table([model], x[2500:]))
        agree = np.mean(pos[np.abs(signal[2500:]) > 0.5] == np.sign(signal[2500:])[np.abs(signal[2500:]) > 0.5])
        self.assertGreater(agree, 0.9)

        # With a cost far larger than any day's edge, the best policy is to do nothing.
        model, _ = train_fullinfo([seg(slice(0, 2000), 0.05)], [seg(slice(2000, 2500), 0.05)], cfg, seed=0)
        pos = greedy_positions(q_table([model], x[2500:]))
        self.assertLess(np.abs(np.diff(pos)).sum(), 5)

    def test_segment_is_scaled_by_weight(self):
        df = fake_asset(fake_prices())
        seg = to_segment(df, cost=0.0002)
        np.testing.assert_allclose(seg.ret, (df["weight"] * df["ret_next"]).to_numpy())
        np.testing.assert_allclose(seg.cost, 0.0002 * df["weight"].to_numpy())


if __name__ == "__main__":
    unittest.main()
