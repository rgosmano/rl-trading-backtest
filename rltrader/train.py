"""Train one agent on one window, and turn trained networks into positions."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .agent import DQNAgent, DQNConfig, ReplayBuffer
from .env import POSITIONS, TradingEnv, step_reward
from .nn import MLP


@dataclass
class TrainConfig:
    cost: float = 0.0002        # 2 basis points per unit of position traded
    epochs: int = 40
    steps_per_epoch: int = 250  # environment steps (each one advances all n_envs episodes)
    n_envs: int = 16
    episode_len: int = 252
    warmup_transitions: int = 2_000  # fill the buffer a little before learning starts
    dqn: DQNConfig = field(default_factory=DQNConfig)


@dataclass
class TrainedModel:
    """Everything needed to act: network weights plus the scaler fitted on training data."""
    sizes: list[int]
    weights: list[np.ndarray]
    mu: np.ndarray
    sigma: np.ndarray

    def q(self, features: np.ndarray, pos: float) -> np.ndarray:
        net = MLP(self.sizes, np.random.default_rng(0))
        net.set_weights(self.weights)
        z = (features - self.mu) / self.sigma
        obs = np.concatenate([z, np.full((len(z), 1), pos)], axis=1)
        return net.forward(obs)


def q_table(models: list[TrainedModel], features: np.ndarray) -> np.ndarray:
    """Q-values for every day and every possible current position.

    Returns shape (days, positions held, actions). With several models the
    Q-values are averaged, which is how the seed ensemble acts.
    """
    out = np.zeros((len(features), len(POSITIONS), len(POSITIONS)))
    for m in models:
        for i, pos in enumerate(POSITIONS):
            out[:, i, :] += m.q(features, pos)
    return out / len(models)


def greedy_positions(qtab: np.ndarray, start_pos: float = 0.0, margin: float = 0.0,
                     allowed: np.ndarray | None = None) -> np.ndarray:
    """Walk forward in time, taking the highest-value action.

    With margin > 0 the position only changes when the best action beats
    keeping the current one by more than `margin` (in Q units, i.e. percent of
    capital). Q-values are noisy estimates, and without a margin two nearly
    equal actions trade places from day to day, paying costs each time.

    `allowed` is an optional boolean mask over actions (e.g. to forbid shorting).
    """
    if allowed is not None:
        qtab = np.where(allowed[None, None, :], qtab, -np.inf)
    held = int(np.argmin(np.abs(POSITIONS - start_pos)))
    path = np.empty(len(qtab), dtype=np.int64)
    for t in range(len(qtab)):
        best = int(qtab[t, held].argmax())
        if qtab[t, held, best] - qtab[t, held, held] > margin:
            held = best
        path[t] = held
    return POSITIONS[path]


def net_returns(positions: np.ndarray, ret_next: np.ndarray, cost: float,
                start_pos: float = 0.0) -> np.ndarray:
    prev = np.concatenate([[start_pos], positions[:-1]])
    return step_reward(positions, prev, ret_next, cost)


def train_agent(
    train_x: np.ndarray, train_r: np.ndarray,
    val_x: np.ndarray, val_r: np.ndarray,
    cfg: TrainConfig, seed: int,
) -> tuple[TrainedModel, list[dict]]:
    """Train on the training window; keep the epoch that did best on validation.

    Validation is used for exactly one decision (when to stop). The test window
    is never passed to this function.
    """
    # Standardise with training-window statistics only.
    mu, sigma = train_x.mean(axis=0), train_x.std(axis=0) + 1e-8
    env = TradingEnv((train_x - mu) / sigma, train_r, cfg.cost,
                     cfg.episode_len, cfg.n_envs, seed=seed)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg.dqn, seed=seed + 10_000)
    buffer = ReplayBuffer(cfg.dqn.buffer_size, env.obs_dim, np.random.default_rng(seed + 20_000))

    def snapshot() -> TrainedModel:
        return TrainedModel(agent.online.sizes, agent.online.get_weights(), mu, sigma)

    total_steps = cfg.epochs * cfg.steps_per_epoch
    decay_steps = cfg.dqn.eps_decay_frac * total_steps
    first_eval_epoch = int(np.ceil(cfg.dqn.eps_decay_frac * cfg.epochs))

    obs = env.reset()
    best_score, best_model, log, step = -np.inf, None, [], 0
    for epoch in range(cfg.epochs):
        losses = []
        for _ in range(cfg.steps_per_epoch):
            frac = min(1.0, step / decay_steps)
            eps = cfg.dqn.eps_start + frac * (cfg.dqn.eps_end - cfg.dqn.eps_start)
            actions = agent.act(obs, eps)
            next_obs, reward, done = env.step(actions)
            keep = ~done  # the next_obs of a finished episode belongs to a new episode
            buffer.add(obs[keep], actions[keep], reward[keep], next_obs[keep])
            obs = next_obs
            if buffer.size >= cfg.warmup_transitions:
                losses.append(agent.update(buffer.sample(cfg.dqn.batch_size)))
            step += 1

        model = snapshot()
        val_pos = greedy_positions(q_table([model], val_x))
        val_score = float(net_returns(val_pos, val_r, cfg.cost).sum())
        log.append({"epoch": epoch, "eps": eps, "loss": float(np.mean(losses)) if losses else np.nan,
                    "val_pnl": val_score})
        # Only consider checkpoints once exploration has wound down; before that
        # the network is half-trained and a good validation score is luck.
        if epoch >= first_eval_epoch - 1 and val_score > best_score:
            best_score, best_model = val_score, model

    return best_model, log
