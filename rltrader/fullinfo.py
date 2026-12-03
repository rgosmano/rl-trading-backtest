"""Q-learning that uses every action's outcome, not just the one taken.

Standard RL has to explore: it only learns what happened after the action it
chose. But a small trader does not move prices, so for any past day we know
exactly what each of the three positions would have earned:

    reward(a) = position(a) * return  -  cost * |position(a) - position held|

and the next state is the same market features with a different "position
held". Nothing is hidden, so nothing needs exploring. Each update therefore
trains all three outputs of the Q-network on their true targets, for a random
day and a random previously-held position. Compared with version 1 (agent.py +
env.py) there is no epsilon-greedy schedule, no replay buffer, and three times
as much learning signal per sample.

The target is still the Double DQN one:

    Q(s, a)  <-  reward(a) + gamma * Q_target(s'_a, argmax_a' Q_online(s'_a, a'))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import POSITIONS, REWARD_SCALE
from .nn import MLP, Adam
from .train import TrainedModel, greedy_positions, net_returns, q_table


@dataclass
class FullInfoConfig:
    cost: float = 0.0002
    hidden: tuple[int, ...] = (16,)
    gamma: float = 0.9
    lr: float = 5e-4
    batch_size: int = 256
    tau: float = 0.01
    max_grad_norm: float = 10.0
    epochs: int = 30
    updates_per_epoch: int = 300
    min_epochs: int = 5   # do not accept a checkpoint before the network has trained a little
    allow_short: bool = True

    @property
    def allowed(self) -> np.ndarray:
        """Boolean mask over POSITIONS: which actions the agent may take."""
        return np.array([self.allow_short, True, True])


@dataclass
class Segment:
    """One asset's contiguous stretch of days inside a window."""
    x: np.ndarray       # features, shape (days, n_features)
    ret: np.ndarray     # next-day return per unit position (already volatility-scaled)
    cost: np.ndarray    # cost per unit of position change on that day


def _stack(segments: list[Segment]):
    """Concatenate segments; `starts` lists rows whose next row is the same asset's next day."""
    x = np.concatenate([s.x for s in segments])
    ret = np.concatenate([s.ret for s in segments])
    cost = np.concatenate([s.cost for s in segments])
    starts, offset = [], 0
    for s in segments:
        starts.append(np.arange(offset, offset + len(s.x) - 1))  # last row has no successor
        offset += len(s.x)
    return x, ret, cost, np.concatenate(starts)


def evaluate(model: TrainedModel, segments: list[Segment], allowed: np.ndarray | None = None) -> float:
    """Average net P&L per asset from acting greedily on each segment."""
    totals = [net_returns(greedy_positions(q_table([model], s.x), allowed=allowed), s.ret, s.cost).sum()
              for s in segments]
    return float(np.mean(totals))


def train_fullinfo(train: list[Segment], val: list[Segment], cfg: FullInfoConfig,
                   seed: int) -> tuple[TrainedModel, list[dict]]:
    x, ret, cost, starts = _stack(train)
    mu, sigma = x.mean(axis=0), x.std(axis=0) + 1e-8
    z = (x - mu) / sigma

    rng = np.random.default_rng(seed)
    sizes = [z.shape[1] + 1, *cfg.hidden, len(POSITIONS)]
    online, target = MLP(sizes, rng), MLP(sizes, rng)
    target.copy_from(online)
    opt = Adam(online.params, lr=cfg.lr)

    B, A = cfg.batch_size, len(POSITIONS)
    rows = np.arange(B * A)
    allowed = cfg.allowed
    holdable = POSITIONS[allowed]                       # positions the agent can be found in
    forbidden = np.where(allowed, 0.0, -np.inf)[None, :]  # added to Q before an argmax
    best_score, best_model, log = -np.inf, None, []
    for epoch in range(cfg.epochs):
        losses = []
        for _ in range(cfg.updates_per_epoch):
            i = rng.choice(starts, size=B)
            held = rng.choice(holdable, size=B)

            # Reward of every action, shape (B, A).
            reward = REWARD_SCALE * (POSITIONS[None, :] * ret[i, None]
                                     - cost[i, None] * np.abs(POSITIONS[None, :] - held[:, None]))

            # Next state for every action: tomorrow's features + the position just chosen.
            s2 = np.concatenate([np.repeat(z[i + 1], A, axis=0),
                                 np.tile(POSITIONS, B)[:, None]], axis=1)
            best_next = (online.forward(s2) + forbidden).argmax(axis=1)
            next_value = target.forward(s2)[rows, best_next].reshape(B, A)
            y = reward + cfg.gamma * next_value

            s = np.concatenate([z[i], held[:, None]], axis=1)
            td = online.forward(s, cache=True) - y
            opt.step(online.backward(np.clip(td, -1.0, 1.0) / B), cfg.max_grad_norm)  # Huber
            target.soft_update_from(online, cfg.tau)
            abs_td = np.abs(td)
            losses.append(float(np.where(abs_td <= 1.0, 0.5 * td * td, abs_td - 0.5).mean()))

        model = TrainedModel(sizes, online.get_weights(), mu, sigma)
        score = evaluate(model, val, allowed)
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_pnl": score})
        if epoch >= cfg.min_epochs - 1 and score > best_score:
            best_score, best_model = score, model
    return best_model, log
