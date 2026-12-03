"""Tests for the cointegration test and the pairs simulator, on data with known answers."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rltrader.pairs import PairsConfig, engle_granger, null_distribution, p_values, simulate_pair


def cointegrated_pair(n=3000, half_life=10.0, gap_sd=0.03, beta=1.5, seed=0):
    """B is a random walk; A = beta * B + a mean-reverting gap."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    log_b = np.log(50) + np.cumsum(rng.normal(0.0002, 0.012, n))
    k = 1 - 0.5 ** (1 / half_life)
    gap = np.zeros(n)
    shock = rng.normal(0, gap_sd * np.sqrt(1 - (1 - k) ** 2), n)
    for t in range(1, n):
        gap[t] = (1 - k) * gap[t - 1] + shock[t]
    log_a = 0.3 + beta * log_b + gap
    return pd.Series(np.exp(log_a), index=idx), pd.Series(np.exp(log_b), index=idx)


def unrelated_pair(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    walk = lambda: pd.Series(50 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, n))), index=idx)
    return walk(), walk()


class TestEngleGranger(unittest.TestCase):
    def test_simulated_critical_value_matches_the_published_one(self):
        # MacKinnon's 5% critical value for two variables with a constant is about -3.34.
        self.assertAlmostEqual(np.quantile(null_distribution(504), 0.05), -3.34, delta=0.08)

    def test_unrelated_walks_are_rejected_about_5_percent_of_the_time(self):
        rng = np.random.default_rng(123)  # different draws from the ones behind the null
        y = np.cumsum(rng.normal(size=(4000, 504)), axis=1)
        x = np.cumsum(rng.normal(size=(4000, 504)), axis=1)
        rate = (p_values(engle_granger(y, x)["stat"], 504) < 0.05).mean()
        self.assertAlmostEqual(rate, 0.05, delta=0.012)

    def test_recovers_a_known_relationship(self):
        a, b = cointegrated_pair(half_life=10, beta=1.5)
        eg = engle_granger(np.log(a.to_numpy()), np.log(b.to_numpy()))
        self.assertAlmostEqual(eg["beta"][0], 1.5, delta=0.05)
        self.assertAlmostEqual(eg["half_life"][0], 10, delta=2.5)
        self.assertLess(p_values(eg["stat"], 504)[0], 0.01)


class TestSimulator(unittest.TestCase):
    def test_makes_money_on_a_truly_cointegrated_pair(self):
        a, b = cointegrated_pair()
        res = simulate_pair(a, b, PairsConfig())
        self.assertGreater(len(res.trades), 20)
        self.assertGreater(res.returns.sum(), 0.2)
        self.assertGreater((res.trades["reason"] == "closed at mean").mean(), 0.8)

    def test_mostly_stays_out_of_unrelated_pairs(self):
        in_market = [float((simulate_pair(*unrelated_pair(seed=s), PairsConfig()).position != 0).mean())
                     for s in range(6)]
        self.assertLess(np.mean(in_market), 0.08)

    def test_past_positions_do_not_depend_on_future_prices(self):
        a, b = cointegrated_pair(n=1500)
        full = simulate_pair(a, b, PairsConfig())
        cut = 1100
        part = simulate_pair(a.iloc[:cut], b.iloc[:cut], PairsConfig())
        pd.testing.assert_series_equal(full.position.iloc[:cut], part.position)
        # Returns match too, except the final day, whose next-day return the short run cannot know.
        np.testing.assert_allclose(full.returns.iloc[:cut - 1], part.returns.iloc[:cut - 1])

    def test_position_is_delayed_by_the_signal_lag(self):
        a, b = cointegrated_pair(n=1500)
        now = simulate_pair(a, b, PairsConfig(signal_lag=0)).position
        late = simulate_pair(a, b, PairsConfig(signal_lag=1)).position
        np.testing.assert_array_equal(late.to_numpy()[1:], now.to_numpy()[:-1])

    def test_accounting_of_a_single_day(self):
        """Long the gap with beta = 1: half long A, half short B, costs and borrow charged."""
        a, b = cointegrated_pair(n=1500, beta=1.0)
        cfg = PairsConfig(cost=0.001, borrow_fee=0.0252)
        res = simulate_pair(a, b, cfg)
        ra, rb = a.pct_change().shift(-1), b.pct_change().shift(-1)
        held = res.position
        # A day in the middle of a trade: no trading cost, just the spread return and the borrow fee.
        mid = [d for d in held.index[1:-1]
               if held[d] != 0 and held.shift(1)[d] == held[d]][5]
        fit = res.fits.loc[:mid]
        trade = res.trades[(res.trades["opened"] < mid) & (res.trades["closed"] >= mid)].iloc[0]
        beta = fit.loc[:trade["opened"], "beta"].iloc[-1]
        wa, wb = held[mid] / (1 + beta), -held[mid] * beta / (1 + beta)
        expected = wa * ra[mid] + wb * rb[mid] - 0.0252 / 252 * max(-wa, -wb)
        self.assertAlmostEqual(res.returns[mid], expected, places=10)

    def test_costs_only_reduce_returns(self):
        a, b = cointegrated_pair()
        free = simulate_pair(a, b, PairsConfig(cost=0.0, borrow_fee=0.0)).returns.sum()
        paid = simulate_pair(a, b, PairsConfig(cost=0.001, borrow_fee=0.02)).returns.sum()
        self.assertGreater(free, paid)


if __name__ == "__main__":
    unittest.main()
