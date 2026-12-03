# Reinforcement learning for trading, with a backtest built to be believed

**Status: work in progress.** I am still extending the backtests, so the versions and results below may change.

A Double DQN trading agent written from scratch in NumPy (no ML library), and a classic
pairs-trading study, all evaluated walk-forward against simple baselines. The project has
four versions:

- **Version 1** trades SPY alone. It does not beat buy-and-hold (Sharpe 0.52 against 0.63).
- **Version 2** trades 12 asset classes with a better learning algorithm. It was developed
  on 2008–2016 and then run once on 2017–2025, which had been kept locked.
- **Version 3** makes the same agent market-neutral, so that being long earns nothing and
  only skill can show up. It lost money on the development years and was not taken further.
- **Version 4** drops machine learning for hypothesis-first pairs trading on 24 economically
  linked pairs, with a cointegration test written from scratch. It found no edge on the
  locked years, and a placebo of mismatched pairs did better.
- **A paper-trading script** follows the version 2 agent forward day by day, with no real
  money, against passive holding.

**Four approaches, one answer.** Once costs, timing and out-of-sample testing were handled
honestly, nothing here found a tradable edge in free daily price data. The one strategy
that made money (version 2) did so by holding assets that went up, which an index fund
does more cheaply.

**Headline result.** On the locked years, version 2 makes money: a Sharpe ratio of 0.40
over the cash rate after costs, positive in 7 of 9 years. But it earns that by being long
almost everything almost all the time (97% of asset-days), and passively holding the same
12 assets earned 0.52. After removing that passive exposure the agent's alpha is
-0.7% a year. **It is profitable, and it has no demonstrated skill.** The same code
recovers a planted signal on synthetic data, so this is a finding about daily prices, not
a broken agent.

![Version 2, holdout years](results_v2_holdout/equity_curves.png)

## Version 2 results

All figures are out of sample, after 2 bp costs, with returns measured over the
Treasury-bill rate. Each position is sized to 10% annual volatility and capital is split
equally across the 12 assets, so the portfolio runs at roughly 6% volatility.

**Holdout, 2017–2025** (run once, after the design was frozen)

| Strategy | Return over cash | Volatility | Sharpe | Max drawdown | Trades / asset / year |
|---|---|---|---|---|---|
| RL agent (30-seed ensemble) | 2.3% | 6.2% | 0.40 | -18.0% | 3.3 |
| Long only, equal risk | 3.1% | 6.3% | 0.52 | -16.7% | 0 |
| 50/200-day moving average | 2.1% | 5.1% | 0.44 | -10.6% | 1.4 |
| 12-month momentum | 2.1% | 5.0% | 0.44 | -12.5% | 11.5 |
| *SPY buy and hold, unscaled* | *12.3%* | *18.5%* | *0.72* | *-33.8%* | *0* |

**Development, 2008–2016** (the years used to make design decisions)

| Strategy | Return over cash | Volatility | Sharpe | Max drawdown | Trades / asset / year |
|---|---|---|---|---|---|
| RL agent (30-seed ensemble) | 3.0% | 5.1% | 0.61 | -7.4% | 15.9 |
| Long only, equal risk | 3.7% | 5.5% | 0.69 | -11.2% | 0 |
| 50/200-day moving average | 2.8% | 4.4% | 0.65 | -5.4% | 1.4 |
| 12-month momentum | 1.8% | 5.3% | 0.36 | -8.6% | 11.9 |
| *SPY buy and hold, unscaled* | *7.0%* | *21.3%* | *0.42* | *-52.5%* | *0* |

What the holdout says:

- **Profitable, but not significantly.** The bootstrap 95% interval on the agent's Sharpe
  is [-0.26, +1.13]. Nine years is too short to distinguish 0.40 from zero.
- **It is the benchmark with a small drag.** Daily correlation with long-only is 0.985 and
  beta is 0.97. Regressing the agent on long-only leaves alpha of -0.7% a year (t = -2.0).
  It beat long-only in 0 of 9 years, and the interval on the Sharpe difference,
  [-0.23, -0.03], excludes zero on the wrong side.
- **Its few active bets lost money.** The agent was short or flat on 3% of asset-days.
  Those departures from simply being long, plus the cost of trading them, are the gap.
- **Development flattered it slightly.** There it was more active (11% short, beta 0.76)
  and closer to long-only (0.61 against 0.69). Six variants were compared on those years,
  so some of that is selection; the holdout is the honest number.
- **Single agents are still unreliable.** The 30 individual seeds average a Sharpe of 0.27
  (range -0.20 to 0.55) and 2 of 30 beat long-only. Random position-taking gives -0.64 to
  +0.41 (5th to 95th percentile).
- **A pre-declared second variant, long or flat only**, scored 0.50 against 0.52 on the
  holdout with a correlation of 0.998 to long-only. Forbidding shorts removes the drag by
  removing nearly all the activity.

![Seeds and positions, holdout](results_v2_holdout/seeds_and_positions.png)

Why does it end up long everything? Because that is the strongest pattern in the data.
Stocks, bonds, gold and property all paid a premium over cash for most of the training
windows, and no price-based feature predicts next-day returns nearly as reliably as that
average does. The agent found the risk premium, which anyone can buy with an index fund.

## Version 3: is there any skill once market exposure is removed?

Version 2's profit could have come from skill or from simply owning assets that rose.
Version 3 separates the two ([rltrader/neutral.py](rltrader/neutral.py)). Each asset's
return has the average return of all 12 subtracted before the agent sees it, and features
are made relative in the same way. Being long everything now earns exactly zero; the only
way to profit is to be long the assets that beat the average and short those that lag.
The learner and all its settings are unchanged from version 2, and only this one design
was tried.

**Development years, 2008–2016**

| Strategy | Return over cash | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| RL agent, market-neutral (30 seeds) | -1.5% | 3.9% | -0.36 | -15.0% |
| Cross-sectional momentum, market-neutral | 1.0% | 4.8% | 0.23 | -6.5% |
| *Long only, equal risk (not neutral)* | *3.7%* | *5.5%* | *0.69* | *-11.2%* |

- The agent lost money in 6 of 9 years and beat only 29% of 200 random long-short
  portfolios. Even with zero trading costs its Sharpe is -0.24.
- 2 of 30 individual seeds had a positive Sharpe; the average was -0.38.
- The bootstrap interval is [-0.90, +0.19], so this is "no evidence of skill" rather than
  "reliably wrong", but there is nothing here to build on.
- A one-line momentum rule did better (0.23), though its interval [-0.29, +0.77] also
  includes zero.

Because it failed on the development years, version 3 was not run on 2017–2025 and is not
paper traded. A design that does not survive development does not get a second chance on
later data.

![Version 3, development years](results_v3_dev/equity_curves.png)

**What this settles.** Taken together: version 2 makes money only through market
exposure, and with that exposure removed the same agent makes nothing. Daily price
history of these 12 funds does not contain an edge that this method can find.

## Version 4: pairs trading, hypothesis first

Versions 1 to 3 searched broadly for any pattern in prices. Version 4 asks one narrow,
classic question instead: do assets with an economic reason to move together drift apart
and snap back often enough to trade? [rltrader/pairs.py](rltrader/pairs.py) does it with
no machine learning:

- **24 pairs fixed in advance**, each with a plain economic link: Coke and Pepsi, Exxon and
  Chevron, Visa and Mastercard, UPS and FedEx, gold and gold miners, two indices of the
  same market, and so on. The list and the reason for each are in the code.
- **Engle–Granger cointegration test, written from scratch.** Regress one log price on the
  other to get a hedge ratio, then test whether the gap between them mean-reverts.
  Critical values come from simulating pairs of unrelated random walks instead of a lookup
  table; the simulated 5% value is -3.35 against the published -3.34.
- **Textbook rules, never tuned.** Refit monthly on the past two years. Trade a pair only
  while it passes the test at 5% and its gap halves in under three months. Open at two
  standard deviations, close at the mean, and give up at four or after three months.
- **Realistic frictions.** 2 bp per leg, 0.5% a year to borrow the short leg, and a
  one-day delay between signal and trade.
- **A placebo.** The same rules on 24 mismatched pairs (each stock paired with an
  unrelated one). If the real pairs do no better, the economics is adding nothing.

| Strategy | Sharpe, 2008–2016 (development) | Sharpe, 2017–2025 (holdout) |
|---|---|---|
| Economic pairs | 0.28 | 0.14 |
| Mismatched pairs (placebo) | -0.11 | 0.58 |
| Economic pairs, no cointegration filter | 0.35 | 0.16 |

What the holdout says:

- **No edge.** Sharpe 0.14 with a bootstrap interval of [-0.40, +0.64], positive in 3 of 9
  years, and 5 of 24 pairs made money. The return over cash was effectively zero.
- **The placebo did better.** Neither number is significant, but a design that loses to
  its own placebo gives no reason to believe in it.
- **The relationships were mostly not there.** Economic pairs passed the cointegration
  test in 17.5% of months in 2008–2016 and 9.3% in 2017–2025. Mismatched pairs passed in
  9.8% and 5.3%, and pure chance is 5%. Sharing an industry roughly doubled the odds of
  looking cointegrated, but that was rarely enough to trade, and less so in recent years.
- **The classic failure pattern.** Trades that closed at the mean won 81% of the time, but
  34 of the 50 trades hit the stop or the time limit instead and lost on average. A wide
  gap was more often a relationship breaking than one about to snap back.
- **Capital sat idle.** Pairs were in a trade only 4% of the time, so even a good Sharpe
  would have earned very little per dollar set aside for it.

Development looked somewhat better (0.28, ahead of the placebo), and nothing was changed
after seeing it. The no-filter variant scored higher on development, but switching to it
after looking would have been exactly the kind of selection this project avoids, and on
the holdout it would not have helped.

![Version 4, holdout years](results_v4_holdout/equity_curves.png)

## Paper trading

[paper_trade.py](paper_trade.py) follows the frozen version 2 agent forward in time. On
Windows, double-click [run_paper_trade.bat](run_paper_trade.bat) once after each US close
(4:20 pm New York time or later); it downloads the latest prices into `data_live/` (separate
from the research data, which stays frozen at the end of 2025), writes the target
holdings for the next session, and scores every past entry against the passive benchmark.
No orders are placed.

The ledger in `paper/ledger.csv` is append-only: a position is written once and never
revised. Rows are tagged `live` when recorded before the session they apply to and
`backfill` when recorded afterwards. Only live rows are a true forward test.

The 2026 models were trained on data through December 2025, so 2026 itself is a period
no part of the project had seen. Backfilled from 2 January to 13 November 2026 (219
sessions):

| Strategy | Return over cash | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| RL agent (30-seed ensemble) | -2.1% | 6.2% | -0.36 | -6.4% |
| Long only, equal risk | -1.5% | 6.8% | -0.23 | -5.5% |

The agent was long 93% of the time and again tracked the benchmark slightly from below.
With 219 days the Sharpe ratios are only known to within about ±2, so this says nothing
on its own; it is consistent with every other result here. The live record began on
17 November 2026.

![Paper account](paper/paper_equity.png)

## What changed between versions, and what each change did

| Change | Why (decided before seeing results) | Effect on development years |
|---|---|---|
| 12 assets instead of one | About ten times the training data for the same network | Per-seed noise still high, but usable |
| Volatility-scaled positions | Makes bonds and equities comparable so one network can learn from both | n/a (needed for pooling) |
| Returns over the cash rate | Version 1 treated cash as earning nothing | n/a (accounting fix) |
| Full-information updates | Trades do not move prices, so every action's reward is known for every past day. No exploration or replay buffer needed. | On synthetic data, pooled: 98% of a planted signal recovered, against 87% for version 1 |
| Decision margin, set on each validation year | Q-values are noisy; near-ties flip daily and pay costs | Sharpe 0.50 → 0.58, trades 44 → 15 a year |
| 30 seeds instead of 10 | Averaging reduces estimation noise | 0.58 → 0.61 |
| Asset-class, market-state and cross-sectional rank features | More context for the agent | **Worse**: 0.50 → 0.25. Dropped. |

Every variant tried on the development years, in full:

| Variant | Ensemble Sharpe | Mean single-seed Sharpe | Trades / asset / year |
|---|---|---|---|
| Full-information learner, 10 seeds | 0.50 | 0.13 | 44 |
| + decision margin | 0.58 | 0.29 | 15 |
| + context features (no margin) | 0.25 | 0.02 | 34 |
| + margin + context features | 0.46 | 0.13 | 15 |
| **+ margin, 30 seeds (frozen design)** | **0.61** | **0.35** | **16** |
| + margin, long or flat only (pre-declared secondary) | 0.63 | 0.51 | 7 |
| *Long only, equal risk (benchmark)* | *0.69* | | *0* |

None beat the benchmark, and the differences among the top three are well inside the
noise (the interval on any of these Sharpe ratios is about ±0.6).

## Version 1 results (SPY only)

Out of sample 2006–2025, 2 bp costs, risk-free rate taken as zero.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Trades / year |
|---|---|---|---|---|---|
| RL agent (ensemble of 10 seeds) | 8.5% | 19.0% | 0.52 | -37.3% | 59 |
| Buy and hold | 10.8% | 19.4% | 0.63 | -55.2% | 0 |
| 50/200-day moving average, long or flat | 8.4% | 13.9% | 0.65 | -33.7% | 1 |
| 12-month momentum, long or short | 4.7% | 19.4% | 0.34 | -40.5% | 7 |

- Bootstrap interval on the Sharpe difference against buy-and-hold: [-0.46, +0.23].
- The ten individual seeds average 0.29 (range 0.11 to 0.45); none beats buy-and-hold.
- Most of the ensemble's showing is 2008 (+15% against -34%). Without that year it is
  0.54 against 0.84.
- Letting it trade on the same close it observes (`--lag 0`), which gives it fresher data,
  makes it *worse* (0.26). A real edge would not weaken with better information.

![Version 1 equity curves](results/equity_curves.png)

## How it works

**The decision problem.** Each day, for each asset, the agent sees ten numbers describing
recent price behaviour (volatility-scaled momentum over 1 to 252 days, distance from
moving averages, RSI, drawdown, a volatility ratio) plus the position it holds. It chooses
short, flat or long. Its reward is the next day's profit minus a cost proportional to how
much it traded.

**The agent.** A network with one hidden layer of 16 units estimates Q(state, action), the
expected discounted future reward of each choice, trained with the Double DQN target. The
forward pass, backpropagation and Adam optimiser are written by hand in
[rltrader/nn.py](rltrader/nn.py) and checked against finite differences.

- Version 1 ([agent.py](rltrader/agent.py), [env.py](rltrader/env.py)) is textbook DQN:
  epsilon-greedy exploration, a replay buffer, one action learned per step.
- Version 2 ([fullinfo.py](rltrader/fullinfo.py)) uses the structure of the problem. A
  small trader does not move prices, so for any historical day the reward of all three
  actions is known exactly and the next state differs only in the position held. Each
  update trains all three outputs on their true targets for a random day and a random
  prior position.

**The backtest.** For each test year the agent is trained from scratch on the ten years
before the validation year, early-stopped on the validation year, and then run on the test
year:

```
train 1997-2006 | validate 2007 | test 2008
train 1998-2007 | validate 2008 | test 2009
...
train 2014-2023 | validate 2024 | test 2025
```

The headline strategy averages the Q-values of all seeds, then changes position only when
the best action beats the current one by a margin chosen on that fold's validation year.

## Why the backtest can be trusted

| Risk | Guard |
|---|---|
| Features peek at the future | Features and position sizes are recomputed on altered price histories and must not change. `tests/` |
| Trading at a price you could not get | Signals are lagged a full day; the looser assumption is reported separately for version 1 |
| Tuning on the test set | Network settings chosen on simulated markets. Version 2 design choices made on 2008–2016 only; 2017–2025 run once after freezing. Every variant tried is listed above. Version 3 failed development and was never run on later years. |
| Rewriting history in the forward test | Paper ledger is append-only and separates rows recorded in advance from rows filled in afterwards |
| Scaling with future statistics | Feature means and standard deviations come from the training window only |
| Windows overlapping at the edges | The last day of each training and validation window is dropped |
| Ignoring costs or financing | One accounting function for every strategy; returns over the bill rate; costs charged on every change in holding, including resizing |
| A lucky seed | All seeds reported, plus a random-strategy distribution for scale |
| Mistaking market exposure for skill | Alpha and beta against the long-only benchmark |
| Mistaking noise for skill | Block-bootstrap intervals on Sharpe ratios and their differences |
| A bug that makes the agent look bad | Synthetic markets with a known answer, below |

One caveat on the holdout: it is locked with respect to this code, but not with respect to
general knowledge. Anyone designing a strategy in 2026 knows roughly what markets did
after 2017, and the version 1 results on SPY for those years were seen before version 2
was designed.

### Checking the agent on markets with a known answer

Average per-asset Sharpe on unseen simulated data
([sanity_check_v2.py](sanity_check_v2.py)):

| Learner | Strong signal (phi = 0.20) | Weak signal (phi = 0.05) | No signal |
|---|---|---|---|
| Version 1, one asset | 2.10 | 0.21 | -0.17 |
| Version 2, one asset | 2.01 | 0.08 | -0.16 |
| Version 2, ten assets pooled | 2.37 | 0.17 | -0.07 |
| A trader told the rule | 2.41 | 0.39 | 0.00 |

Pooling is what helps: with ten assets the agent recovers 98% of a strong signal. A weak
signal is recovered less than half, which is a fair picture of what to expect from real
data, where any signal is weaker still. On markets with no signal the result is slightly
negative because the agent still trades a little and pays for it; a positive number there
would indicate leakage.

Network size was also chosen on simulated markets
([tune_on_synthetic.py](tune_on_synthetic.py)): two layers of 64 units captured a quarter
of the planted signal, one layer of 16 captured 80%. With about 2,500 training days per
asset, a large network memorises noise.

## Limitations

- **Price-only inputs.** Nothing here that a trend-follower in 1990 did not have. The one
  attempt to add context made things worse.
- **Simplified execution.** Fills at the close with a flat proportional cost. No market
  impact, no borrow fees on shorts, leverage financed at the bill rate.
- **Short histories.** Most non-equity ETFs start between 2002 and 2006, so early folds
  are trained mostly on equities.
- **Nine-year test windows.** A Sharpe ratio measured over nine years has a standard error
  near 0.33. Almost no comparison in this project is statistically significant, and the
  one that is (agent worse than long-only on the holdout) is small in size.
- **The benchmark era was kind.** Stocks and bonds both rose for most of 2009–2021, which
  makes "always long" hard to beat and easy to learn.

## Possible extensions

1. **Supervised baseline on the same features** (ridge regression on next-day return), to
   separate "the features have no signal" from "RL fails to extract it".
2. **Different information**: volume, term structure, implied volatility, fundamentals,
   or intraday bars where microstructure matters more than risk premia. Four versions on
   daily prices have now given the same answer, so more modelling on this data is
   unlikely to change it.
3. **Pairs within a stricter relationship**, such as share classes of the same company or
   an ETF against its own holdings, where the economic tie is mechanical rather than
   "same industry". Version 4 suggests industry ties are too loose.

A note on an idea that does not work: subtracting the benchmark's return from the reward
(so that being long "earns nothing") changes nothing, because the amount subtracted is
the same for every action and so never changes which action is best. Removing market
exposure has to be done in the returns and the positions, as version 3 does.

## Running it

Requires Python 3.11+ with `numpy`, `pandas`, `matplotlib` and `yfinance`
(`pip install -r requirements.txt`). Prices are cached in `data/`, so results reproduce
exactly.

```bash
python -m unittest discover -s tests -v                 # 40 correctness tests, a few seconds
python sanity_check.py                                  # version 1 on synthetic markets
python sanity_check_v2.py                               # version 2 on synthetic markets
python run_experiment.py                                # version 1 on SPY, about a minute
python run_portfolio.py                                 # version 2, development years, about two minutes
python run_portfolio.py --holdout                       # version 2, holdout years
python run_neutral.py                                   # version 3, development years
python run_pairs.py                                     # version 4, development years
python run_pairs.py --holdout                           # version 4, holdout years
python paper_trade.py                                   # paper trading: run after each US close
```

## Layout

```
rltrader/
  data.py         download and cache prices
  features.py     state features, past data only
  universe.py     the 12-asset panel: volatility sizing, cash rate, optional context features
  env.py          trading environment and the P&L accounting
  nn.py           neural network, backpropagation, Adam (NumPy)
  agent.py        version 1: Double DQN with exploration and replay
  fullinfo.py     version 2: Double DQN trained on every action's known outcome
  train.py        version 1 training loop; turning Q-values into positions
  walkforward.py  version 1 rolling folds
  portfolio.py    version 2 rolling folds, decision margin, portfolio accounting, baselines
  backtest.py     metrics, single-asset baselines, bootstrap test
  plots.py        figures
  neutral.py      version 3: relative returns and features, balanced long-short positions
  pairs.py        version 4: the 24 pairs, Engle-Granger test, pairs trading simulator
tests/                          40 tests
results/, results_lag0/         version 1
results_v2_dev/                 version 2, development years, frozen design
results_v2_holdout/             version 2, holdout years
results_v2_holdout_longflat/    version 2, holdout years, long-or-flat variant
results_v2_ablation/            every variant compared on development years
results_v3_dev/                 version 3, development years
results_v4_dev/, _holdout/      version 4, both periods (per-pair tables and every trade)
paper_trade.py, paper/          paper trading: ledger, daily P&L, next-session targets
run_paper_trade.bat             double-click launcher for paper_trade.py on Windows
data/                           research prices, frozen at the end of 2025
data_live/                      prices refreshed by paper_trade.py
```

This is a research exercise, not investment advice.

## Data

Price data is downloaded from Yahoo Finance on first run and cached under `data/`. It is not redistributed in this repository, so run the scripts once with an internet connection to rebuild it.
