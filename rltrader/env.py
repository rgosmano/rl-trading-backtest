"""The trading environment the agent learns in.

State   : today's features plus the position currently held.
Action  : the position to hold over the next day, chosen from POSITIONS.
Reward  : position * next-day return - cost * |change in position|   (times REWARD_SCALE)

The environment runs n_envs independent episodes at once (each starting on a
random day of the training window). That is only a speed trick: one NumPy call
steps all of them. With n_envs=1 it is an ordinary single environment.

There is no terminal state. Trading is a continuing task, so an episode ending
just means "jump to a new random start"; the agent always bootstraps from the
next state. The discount factor keeps the value function finite.
"""

from __future__ import annotations

import numpy as np

POSITIONS = np.array([-1.0, 0.0, 1.0])  # short, flat, long
REWARD_SCALE = 100.0  # daily returns are ~0.01; this puts rewards near 1


def step_reward(new_pos, old_pos, ret_next, cost):
    """Net one-day P&L per unit of capital. The single source of truth for accounting."""
    return new_pos * ret_next - cost * np.abs(new_pos - old_pos)


class TradingEnv:
    def __init__(
        self,
        features: np.ndarray,
        ret_next: np.ndarray,
        cost: float,
        episode_len: int = 252,
        n_envs: int = 16,
        positions: np.ndarray = POSITIONS,
        seed: int = 0,
    ):
        assert len(features) == len(ret_next)
        self.features = np.asarray(features, dtype=np.float64)
        self.ret_next = np.asarray(ret_next, dtype=np.float64)
        self.cost = cost
        self.episode_len = min(episode_len, len(features))
        self.n_envs = n_envs
        self.positions = np.asarray(positions, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.n_steps = len(features)
        self.obs_dim = self.features.shape[1] + 1
        self.n_actions = len(self.positions)

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.features[self.t], self.pos[:, None]], axis=1)

    def _random_starts(self, n: int) -> np.ndarray:
        return self.rng.integers(0, self.n_steps - self.episode_len + 1, size=n)

    def reset(self) -> np.ndarray:
        self.t = self._random_starts(self.n_envs)
        self.steps_left = np.full(self.n_envs, self.episode_len)
        # Random starting position, so the agent sees every (state, position) pair.
        self.pos = self.rng.choice(self.positions, size=self.n_envs)
        return self._obs()

    def step(self, actions: np.ndarray):
        new_pos = self.positions[actions]
        reward = REWARD_SCALE * step_reward(new_pos, self.pos, self.ret_next[self.t], self.cost)
        self.pos = new_pos
        self.t = self.t + 1
        self.steps_left = self.steps_left - 1

        # The observation that follows the last step of an episode needs features
        # one row past the data, which do not exist. Flag those transitions so the
        # caller can drop them, then restart the finished episodes.
        done = (self.steps_left == 0) | (self.t >= self.n_steps)
        if done.any():
            n = int(done.sum())
            self.t[done] = self._random_starts(n)
            self.steps_left[done] = self.episode_len
            self.pos[done] = self.rng.choice(self.positions, size=n)
        return self._obs(), reward, done
