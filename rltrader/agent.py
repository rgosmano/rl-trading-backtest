"""Double DQN (van Hasselt et al., 2016) with experience replay and a target network.

Q(s, a) estimates the discounted sum of future rewards from taking action a in
state s and acting greedily afterwards. The network is trained to satisfy

    Q(s, a)  =  r + gamma * Q_target(s', argmax_a' Q_online(s', a'))

"Double" refers to the right-hand side: the online network picks the next
action and the target network scores it. Plain DQN uses one network for both,
which systematically overestimates values when rewards are noisy, and daily
returns are about as noisy as rewards get.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nn import MLP, Adam


@dataclass
class DQNConfig:
    # One small hidden layer. On synthetic markets (tune_on_synthetic.py) a 64x64
    # network memorised noise and captured ~25% of the planted signal; this one
    # captures ~80%. Ten years of daily data is only ~2,500 samples.
    hidden: tuple[int, ...] = (16,)
    gamma: float = 0.9          # discount; 0.9 means an effective horizon of ~10 trading days
    lr: float = 5e-4
    batch_size: int = 128
    buffer_size: int = 100_000
    tau: float = 0.01           # target network moves 1% toward the online network per update
    max_grad_norm: float = 10.0
    eps_start: float = 1.0      # exploration: probability of a random action
    eps_end: float = 0.05
    eps_decay_frac: float = 0.5  # fraction of training over which eps falls linearly


class ReplayBuffer:
    """Fixed-size ring buffer of (state, action, reward, next_state) transitions."""

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.s = np.zeros((capacity, obs_dim))
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity)
        self.s2 = np.zeros((capacity, obs_dim))
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.rng = rng

    def add(self, s, a, r, s2) -> None:
        n = len(a)
        idx = (self.ptr + np.arange(n)) % self.capacity
        self.s[idx], self.a[idx], self.r[idx], self.s2[idx] = s, a, r, s2
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx]


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig, seed: int = 0):
        self.cfg = cfg
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
        sizes = [obs_dim, *cfg.hidden, n_actions]
        self.online = MLP(sizes, self.rng)
        self.target = MLP(sizes, self.rng)
        self.target.copy_from(self.online)
        self.opt = Adam(self.online.params, lr=cfg.lr)

    def act(self, obs: np.ndarray, eps: float) -> np.ndarray:
        """Epsilon-greedy: random action with probability eps, otherwise the best one."""
        greedy = self.online.forward(obs).argmax(axis=1)
        random = self.rng.integers(0, self.n_actions, size=len(obs))
        return np.where(self.rng.random(len(obs)) < eps, random, greedy)

    def update(self, batch) -> float:
        s, a, r, s2 = batch
        rows = np.arange(len(a))

        # Double DQN target: online net chooses, target net evaluates.
        best_next = self.online.forward(s2).argmax(axis=1)
        y = r + self.cfg.gamma * self.target.forward(s2)[rows, best_next]

        q = self.online.forward(s, cache=True)
        td = q[rows, a] - y

        # Huber loss: quadratic for small errors, linear for large ones, so a
        # single crash day cannot blow up the gradient. Its derivative is clip(td).
        d_out = np.zeros_like(q)
        d_out[rows, a] = np.clip(td, -1.0, 1.0) / len(a)
        self.opt.step(self.online.backward(d_out), self.cfg.max_grad_norm)
        self.target.soft_update_from(self.online, self.cfg.tau)

        abs_td = np.abs(td)
        return float(np.where(abs_td <= 1.0, 0.5 * td * td, abs_td - 0.5).mean())
