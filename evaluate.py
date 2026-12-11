"""evaluate : comparing with becnhmark

    python evaluate.py [--synthetic]

benchmark: SAC / equally weighted assets / equally weighted strategies / best single strategy (selected on training set, not test set)
      / random strategy weights / SPY buy and hold. Also testing on the VIX>25 subset.
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import (MODEL_DIR, RESULTS_DIR, SEED, TRAIN_END, FEE,
                    ASSETS, STRATEGIES, N_STRAT)
from data import build_dataset, train_test_split
from env import StrategyAllocEnv


def perf_stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    r = np.diff(np.log(values))
    ann = 252
    mu = r.mean() * ann
    vol = r.std() * np.sqrt(ann) + 1e-12
    downside = np.sqrt(np.mean(np.minimum(0, r) ** 2)) * np.sqrt(ann) + 1e-12
    peak = np.maximum.accumulate(values)
    mdd = float(np.max(1 - values / peak))
    return {
        "total return": f"{values[-1] / values[0] - 1:+.1%}",
        "annualized return": f"{mu:+.1%}",
        "annualized volatility": f"{vol:.1%}",
        "Sharpe": f"{mu / vol:+.2f}",
        "Sortino": f"{mu / downside:+.2f}",
        "maximum drawdown": f"{mdd:.1%}",
    }


def run_weights(rets: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    """weights: (T, N) 逐日目标权重 -> 净值序列与日均换手。

    对齐规则(与 env 一致,防前视):weights[t] 是 t 日收盘后确定的目标,
    作用于 t+1 日收益;若写成 weights[t] @ rets[t] 等于用当日收盘信息
    交易当日收益,是典型的前视偏差。
    """
    w = np.zeros(rets.shape[1])
    w[-1] = 1.0
    vals, tos = [1.0], []
    for t in range(len(rets) - 1):
        w_new = weights[t]
        to = float(np.abs(w_new - w).sum())
        tos.append(to)
        vals.append(vals[-1] * np.exp(float(w_new @ rets[t + 1]) - to * FEE))
        w = w_new
    return np.array(vals[1:]), float(np.mean(tos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    df, feature_cols, ret_cols, strat_w = build_dataset(synthetic=args.synthetic)
    (train_df, train_w), (test_df, test_w) = train_test_split(df, strat_w)
    test_rets = test_df[ret_cols].to_numpy()
    n_test = len(test_df)

    # ---- SAC 顺序跑测试集 ----
    env = StrategyAllocEnv(test_df, feature_cols, ret_cols, test_w,
                           episode_len=n_test - 2,
                           random_start=False, seed=SEED)
    venv = DummyVecEnv([lambda: env])
    venv = VecNormalize.load(str(MODEL_DIR / "vecnormalize.pkl"), venv)
    venv.training = False
    venv.norm_reward = False
    model = SAC.load(str(MODEL_DIR / "sac_alpha_alloc"), env=venv)
    obs = venv.reset()
    vals, alphas = [1.0], []
    for _ in range(n_test):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, info = venv.step(action)
        vals.append(float(info[0]["value"]))
        alphas.append(info[0]["alpha"])
        if bool(dones[0]):
            break
    vals = np.array(vals)
    alphas = np.array(alphas)
    sac_to = float(np.abs(np.diff(
        np.einsum("tk,tkn->tn", alphas, test_w[:len(alphas)]), axis=0)).sum(axis=1).mean())

    # ---- 基准 ----
    eqw_assets = np.full((n_test, len(ASSETS)), 1.0 / len(ASSETS))
    eqw_assets_vals, eqw_a_to = run_weights(test_rets, eqw_assets)
    eqw_strat_w = np.einsum("tkn->tn", test_w) / N_STRAT
    eqw_strat_vals, eqw_s_to = run_weights(test_rets, eqw_strat_w)
    # 最佳单策略:在训练集上选(不用测试集信息)
    train_rets = train_df[ret_cols].to_numpy()
    train_strat_vals = [run_weights(train_rets, train_w[:, k, :])[0][-1]
                        for k in range(N_STRAT)]
    best_k = int(np.argmax(train_strat_vals))
    best_vals, best_to = run_weights(test_rets, test_w[:, best_k, :])
    rng = np.random.default_rng(SEED)
    rand_w = np.einsum("tk,tkn->tn",
                       rng.dirichlet(np.ones(N_STRAT), size=n_test), test_w)
    rand_vals, rand_to = run_weights(test_rets, rand_w)
    spy_w = np.zeros((n_test, len(ASSETS)))
    spy_w[:, ASSETS.index("SPY")] = 1.0
    spy_vals, spy_to = run_weights(test_rets, spy_w)

    d0, d1 = test_df.index[0], test_df.index[-1]
    rows = []
    for name, v, to in [("SAC 策略分配", vals, sac_to),
                        ("等权资产", eqw_assets_vals, eqw_a_to),
                        ("等权策略", eqw_strat_vals, eqw_s_to),
                        (f"最佳单策略({STRATEGIES[best_k]})", best_vals, best_to),
                        ("随机策略权重", rand_vals, rand_to),
                        ("SPY 买入持有", spy_vals, spy_to)]:
        s = perf_stats(v)
        s["日均换手"] = f"{to:.2%}"
        rows.append(pd.Series(s, name=name))
    print(f"\n===== 测试集绩效({d0.date()} ~ {d1.date()}) =====")
    print(pd.DataFrame(rows).to_string())
    print("\nSAC 期末策略权重",
          dict(zip(STRATEGIES, np.round(alphas[-1], 3))))

    # ---- 压力日(VIX>25)子集:各策略当日收益均值 ----
    vix = test_df["vix"].to_numpy() * 100
    stress = vix > 25
    if stress.sum() > 20:
        print(f"\n----- 压力日(VIX>25,共 {stress.sum()} 天)日均收益 -----")
        sac_daily = np.diff(np.log(vals))
        series = {
            "SAC": sac_daily,
            "等权策略": np.diff(np.log(eqw_strat_vals)),
            "SPY": np.diff(np.log(spy_vals)),
        }
        for name, r in series.items():
            rs = r[stress[1:len(r) + 1]] if len(r) >= stress.sum() else r
            print(f"{name}: 日均 {rs.mean() * 100:+.3f}%  (全样本 {r.mean() * 100:+.3f}%)")

    plt.figure(figsize=(10, 5))
    for name, v in [("SAC", vals), ("equal assets", eqw_assets_vals),
                    ("equal strategies", eqw_strat_vals),
                    ("best single", best_vals), ("SPY", spy_vals)]:
        plt.plot(v, label=name)
    plt.yscale("log")
    plt.legend()
    plt.title("Equity curves (log scale, test set, after costs)")
    plt.tight_layout()
    out = RESULTS_DIR / "equity.png"
    plt.savefig(out, dpi=120)
    print(f"[eval] 净值曲线已存 {out}")


if __name__ == "__main__":
    main()
