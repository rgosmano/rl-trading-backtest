"""Tests for the market-neutral framing and for the paper-trading ledger."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paper_trade
from rltrader import universe
from rltrader.fullinfo import FullInfoConfig
from rltrader.neutral import neutralise, relative_panel
from rltrader.nn import MLP
from rltrader.portfolio import portfolio_returns
from rltrader.train import TrainedModel


def fake_prices(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))), index=idx, name="close")


def fake_asset(close, live=False):
    cash = pd.Series(0.0001, index=close.index)
    with mock.patch.object(universe, "load_prices", return_value=close):
        return universe.build_asset("FAKE", 1, cash, live=live)


def fake_panel(n_assets=4, live=False, **kw):
    return {f"A{k}": fake_asset(fake_prices(seed=k, **kw), live) for k in range(n_assets)}


class TestMarketNeutral(unittest.TestCase):
    def test_relative_returns_sum_to_zero_every_day(self):
        rel = relative_panel(fake_panel())
        wide = pd.DataFrame({t: df["rel_ret"] for t, df in rel.items()})
        self.assertLess(wide.sum(axis=1).abs().max(), 1e-12)

    def test_being_long_everything_earns_nothing(self):
        panel = relative_panel(fake_panel())
        longs = neutralise({t: pd.Series(1.0, index=df.index) for t, df in panel.items()})
        port, _ = portfolio_returns(longs, panel, cost=0.0002)
        self.assertLess(port.abs().max(), 1e-12)

    def test_neutral_positions_balance(self):
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2021-01-01", periods=50)
        raw = {t: pd.Series(rng.choice([-1.0, 0.0, 1.0], 50), index=idx) for t in "ABCDE"}
        self.assertLess(pd.DataFrame(neutralise(raw)).sum(axis=1).abs().max(), 1e-12)

    def test_relative_features_use_no_future_data(self):
        base = {f"A{k}": fake_prices(seed=k) for k in range(4)}
        day = base["A0"].index[900]

        def build(prices):
            cash = pd.Series(0.0, index=prices["A0"].index)
            out = {}
            for t, close in prices.items():
                with mock.patch.object(universe, "load_prices", return_value=close):
                    out[t] = universe.build_asset(t, 1, cash)
            return relative_panel(out)

        shocked = {t: c.copy() for t, c in base.items()}
        for c in shocked.values():
            c.loc[c.index >= day] *= 1.3
        a, b = build(base)["A2"].loc[day], build(shocked)["A2"].loc[day]
        drop = ["ret_next", "rel_ret"]
        pd.testing.assert_series_equal(a.drop(drop), b.drop(drop))


class TestLiveRows(unittest.TestCase):
    def test_live_frame_adds_exactly_the_rows_without_a_return(self):
        close = fake_prices()
        hist, live = fake_asset(close), fake_asset(close, live=True)
        pd.testing.assert_frame_equal(live.loc[hist.index], hist)
        extra = live.index.difference(hist.index)
        self.assertEqual(list(extra), [close.index[-1], close.index[-1] + pd.offsets.BDay(1)])
        self.assertTrue(live.loc[extra, "ret_next"].isna().all())

    def test_next_session_row_matches_what_a_backtest_sees_later(self):
        """The row issued tonight for tomorrow must equal tomorrow's backtest row."""
        close = fake_prices()
        tonight = fake_asset(close.iloc[:-2], live=True)
        later = fake_asset(close)
        day = tonight.index[-1]
        cols = [c for c in tonight.columns if c != "ret_next"]
        pd.testing.assert_series_equal(tonight.loc[day, cols], later.loc[day, cols])


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patcher = mock.patch.object(paper_trade, "LEDGER", Path(self.tmp.name) / "ledger.csv")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        rng = np.random.default_rng(0)
        net = MLP([11, 16, 3], rng)
        model = TrainedModel(net.sizes, net.get_weights(), np.zeros(10), np.ones(10))
        self.bundle = {"year": 2025, "models": [model], "margin": 0.0, "tickers": ["A0", "A1"]}
        self.cfg = FullInfoConfig()

    def panel(self, n):
        return fake_panel(2, live=True, n=n)

    def test_ledger_is_append_only_and_tags_phases(self):
        p1 = self.panel(1400)
        last1 = fake_prices(n=1400).index[-1]
        ledger = paper_trade.extend_ledger(paper_trade.load_ledger(), self.bundle, p1, self.cfg, last1)
        first = ledger.copy()
        self.assertEqual(set(ledger.loc[ledger["date"] > last1, "phase"]), {"live"})
        self.assertEqual(set(ledger.loc[ledger["date"] <= last1, "phase"]), {"backfill"})
        self.assertEqual(int(ledger.duplicated(["date", "ticker"]).sum()), 0)

        # Same data again: nothing is added.
        again = paper_trade.extend_ledger(paper_trade.load_ledger(), self.bundle, p1, self.cfg, last1)
        self.assertEqual(len(again), len(first))

        # Three more sessions arrive: old rows are untouched, new ones appended.
        p2 = self.panel(1403)
        last2 = fake_prices(n=1403).index[-1]
        grown = paper_trade.extend_ledger(paper_trade.load_ledger(), self.bundle, p2, self.cfg, last2)
        self.assertEqual(len(grown), len(first) + 3 * 2)
        merged = grown.merge(first, on=["date", "ticker"], suffixes=("", "_old"))
        self.assertTrue((merged["signal"] == merged["signal_old"]).all())
        self.assertTrue((merged["phase"] == merged["phase_old"]).all())
        # A row that was issued live stays live after its session has passed.
        self.assertIn("live", set(grown.loc[grown["date"] <= last2, "phase"]))

    def test_scoring_ignores_sessions_that_have_not_finished(self):
        p = self.panel(1400)
        last = fake_prices(n=1400).index[-1]
        ledger = paper_trade.extend_ledger(paper_trade.load_ledger(), self.bundle, p, self.cfg, last)
        net = paper_trade.score(ledger, p, cost=0.0002)
        self.assertLess(net.index.max(), last)
        self.assertFalse(net[[paper_trade.AGENT, paper_trade.BENCH]].isna().any().any())


if __name__ == "__main__":
    unittest.main()
