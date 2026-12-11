"""策略分配环境。

- 动作: Box(K,) -> softmax -> 策略权重 alpha
- 最终资产权重 w = alpha @ strat_w[t] (K 个策略在 t 日的目标权重)
- 换手与手续费按最终资产权重计算(因为真正交易的是 ETF)
- 奖励: 滚动 Sortino - 换手惩罚 - 回撤惩罚
"""
import numpy as np
import gymnasium as gym
from collections import deque

from config import (
    N_ASSETS, N_STRAT, EPISODE_LEN, FEE, TURNOVER_PENALTY_SCALE,
    DD_THRESHOLD, DD_PENALTY_SCALE, SORTINO_WINDOW, REWARD_CLIP,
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
        self.w[-1] = 1.0  # SGOV 现金腿开局
        self.value, self.peak, self.dd = 1.0, 1.0, 0.0
        self.ret_hist: deque = deque(maxlen=SORTINO_WINDOW)
        return self._obs(), {}

    def step(self, action):
        alpha = _softmax(np.asarray(action, dtype=np.float64))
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
        downside = np.sqrt(np.mean(np.minimum(0.0, arr) ** 2)) + 1e-8
        sortino = float(np.mean(arr) / downside)
        turnover_pen = turnover * FEE * TURNOVER_PENALTY_SCALE
        dd_pen = max(0.0, self.dd - DD_THRESHOLD) * DD_PENALTY_SCALE
        reward = float(np.clip(sortino - turnover_pen - dd_pen,
                               -REWARD_CLIP, REWARD_CLIP))

        self.w, self.t = w_new, self.t + 1
        done = (self.t - self.start) >= self.episode_len or self.t + 1 >= self.n - 1
        info = {"value": self.value, "weights": w_new.copy(),
                "alpha": alpha.copy(), "turnover": turnover,
                "drawdown": self.dd}
        return self._obs(), reward, done, False, info
