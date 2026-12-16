"""Strategy allocation environment.

- Action: Box(K,) -> softmax -> (alpha)each strategy has its own weight for each asset
- Final asset weights: w = alpha * strat_w[t] (target weights of the K strategies on day t)
- Turnover and transaction fees are computed on final asset weights (since ETFs are traded directly)
- Reward: daily Sortino-aligned step reward (today's return / 5d floored downside vol) - turnover penalty - drawdown penalty
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np

from config import (
    CASH_IDX,
    DD_PENALTY_SCALE,
    DD_THRESHOLD,
    DOWNSIDE_LOSS_WEIGHT,
    DOWNSIDE_VOL_FLOOR,
    EPISODE_LEN,
    FEE,
    N_ASSETS,
    N_STRAT,
    REWARD_CLIP,
    SORTINO_WINDOW,
    TURNOVER_PENALTY_SCALE,
)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


class StrategyAllocEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, df, feature_cols, ret_cols, strat_w: np.ndarray,
                 episode_len: int = EPISODE_LEN,
                 random_start: bool = True, seed: int | None = None):
        super().__init__()
        self.feat = df[feature_cols].to_numpy(dtype=np.float64)
        self.rets = df[ret_cols].to_numpy(dtype=np.float64)
        self.strat_w = strat_w
        self.n = len(df)
        self.episode_len = episode_len
        self.random_start = random_start
        self.rng = np.random.default_rng(seed)

        self.action_space = gym.spaces.Box(
            low=-3.0, high=3.0, shape=(N_STRAT,), dtype=np.float32)
        obs_dim = self.feat.shape[1] + N_ASSETS + 1
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

    def _obs(self) -> np.ndarray:
        return np.concatenate(
            [self.feat[self.t], self.w, [self.dd]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        max_start = self.n - self.episode_len - 2
        self.start = int(self.rng.integers(0, max(1, max_start))) if self.random_start else 0
        self.t = self.start
        self.w = np.zeros(N_ASSETS)
        self.w[CASH_IDX] = 1.0  # start in SGOV cash leg
        self.value, self.peak, self.dd = 1.0, 1.0, 0.0
        self.ret_hist: deque = deque(maxlen=SORTINO_WINDOW)
        return self._obs(), {}

    def step(self, action):
        #alpha is the weight of each srategy, sum up to 1
        alpha = _softmax(np.asarray(action, dtype=np.float64))
        #strat_w is the weight of each asset per each strategy
        w_new = alpha @ self.strat_w[self.t]

        r = self.rets[self.t + 1]
        turnover = float(np.abs(w_new - self.w).sum())
        cost = turnover * FEE
        net_r = float(w_new @ r) - cost

        self.value *= np.exp(net_r)
        self.peak = max(self.peak, self.value)
        self.dd = 1.0 - self.value / self.peak

        self.ret_hist.append(net_r)
        arr = np.asarray(self.ret_hist)
        # 5-day local downside volatility with a 0.5%/day floor (no 1e-8 spike on all-up streaks)
        downside = max(float(np.sqrt(np.mean(np.minimum(0.0, arr) ** 2))), DOWNSIDE_VOL_FLOOR)
        # Daily step-aligned Sortino signal: rewards TODAY's single-day action (not 30-day average),
        # penalising negative daily returns asymmetrically to maximise Sortino over the episode.
        step_sortino = float((net_r + DOWNSIDE_LOSS_WEIGHT * min(0.0, net_r)) / downside)
        turnover_pen = turnover * FEE * TURNOVER_PENALTY_SCALE
        dd_pen = max(0.0, self.dd - DD_THRESHOLD) * DD_PENALTY_SCALE
        reward = float(np.clip(step_sortino - turnover_pen - dd_pen,
                               -REWARD_CLIP, REWARD_CLIP))

        self.w, self.t = w_new, self.t + 1
        done = (self.t - self.start) >= self.episode_len or self.t + 1 >= self.n - 1
        info = {"value": self.value, "weights": w_new.copy(),
                "alpha": alpha.copy(), "turnover": turnover,
                "drawdown": self.dd}
        return self._obs(), reward, done, False, info
