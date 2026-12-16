"""Evaluation script: compare SAC policy against all 7 underlying base strategies
and market benchmarks (Equal-Weight Strategies, Equal-Weight Assets, QQQ Buy & Hold),
including the VIX > 25 stress-day subset.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import (
    ASSETS,
    BENCHMARK_ASSET,
    CASH_IDX,
    FEE,
    MODEL_DIR,
    N_STRAT,
    RESULTS_DIR,
    SEED,
    STRATEGIES,
)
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
    """Convert daily target weights (T, N) to equity curve and average daily turnover.

    Alignment rule (matches env to prevent look-ahead bias): weights[t] are determined
    after day t's close and applied to day t+1's returns. Writing weights[t] @ rets[t]
    would trade day t's returns using day t's close information (classic look-ahead bias).
    """
    w = np.zeros(rets.shape[1])
    w[CASH_IDX] = 1.0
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

    # ---- Run SAC sequentially on test set ----
    env = StrategyAllocEnv(test_df, feature_cols, ret_cols, test_w,
                           episode_len=n_test - 2,
                           random_start=False, seed=SEED)
    venv = DummyVecEnv([lambda: env])
    venv = VecNormalize.load(str(MODEL_DIR / "vecnormalize.pkl"), venv)
    venv.training = False
    venv.norm_reward = False
    #trained model saved to zip file, load it and run the evaluation
    model = SAC.load(str(MODEL_DIR / "sac_alpha_alloc.zip"), env=venv)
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

    # ---- Individual base strategies + aggregate benchmarks ----
    train_rets = train_df[ret_cols].to_numpy()
    train_strat_vals = [run_weights(train_rets, train_w[:, k, :])[0][-1]
                        for k in range(N_STRAT)]
    best_k = int(np.argmax(train_strat_vals))

    indiv_curves: dict[str, tuple[np.ndarray, float]] = {}
    for k, s_name in enumerate(STRATEGIES):
        indiv_curves[s_name] = run_weights(test_rets, test_w[:, k, :])

    eqw_strat_w = np.einsum("tkn->tn", test_w) / N_STRAT
    eqw_strat_vals, eqw_s_to = run_weights(test_rets, eqw_strat_w)
    eqw_assets = np.full((n_test, len(ASSETS)), 1.0 / len(ASSETS))
    eqw_assets_vals, eqw_a_to = run_weights(test_rets, eqw_assets)
    bh_w = np.zeros((n_test, len(ASSETS)))
    bh_w[:, ASSETS.index(BENCHMARK_ASSET)] = 1.0
    bh_vals, bh_to = run_weights(test_rets, bh_w)

    d0, d1 = test_df.index[0], test_df.index[-1]
    benchmarks = [("SAC Allocation", vals, sac_to)]
    for k, s_name in enumerate(STRATEGIES):
        tag = f"Strategy: {s_name} (*)" if k == best_k else f"Strategy: {s_name}"
        s_vals, s_to = indiv_curves[s_name]
        benchmarks.append((tag, s_vals, s_to))
    benchmarks.extend([
        ("Equal-Weight Strategies", eqw_strat_vals, eqw_s_to),
        ("Equal-Weight Assets", eqw_assets_vals, eqw_a_to),
        (f"{BENCHMARK_ASSET} Buy & Hold", bh_vals, bh_to),
    ])

    rows = []
    for name, v, to in benchmarks:
        s = perf_stats(v)
        s["avg daily turnover"] = f"{to:.2%}"
        rows.append(pd.Series(s, name=name))
    print(f"\n===== Test Set Performance ({d0.date()} ~ {d1.date()}) =====")
    print("(*) = best single strategy selected on training set only")
    print(pd.DataFrame(rows).to_string())
    print("\nSAC average strategy weights (test set):",
          {s: float(np.round(alphas[:, k].mean(), 3)) for k, s in enumerate(STRATEGIES)})
    print("SAC final strategy weights:",
          {s: float(np.round(alphas[-1, k], 3)) for k, s in enumerate(STRATEGIES)})

    # ---- Stress days (VIX > 25) subset: mean daily return per strategy ----
    vix = test_df["vix"].to_numpy() * 100
    stress = vix > 25
    if stress.sum() > 20:
        print(f"\n----- Stress Days (VIX > 25, {stress.sum()} days) Mean Daily Return -----")
        series = {"SAC Allocation": np.diff(np.log(vals))}
        for s_name in STRATEGIES:
            series[f"Strategy: {s_name}"] = np.diff(np.log(indiv_curves[s_name][0]))
        series["Equal-Weight Strategies"] = np.diff(np.log(eqw_strat_vals))
        series[f"{BENCHMARK_ASSET} Buy & Hold"] = np.diff(np.log(bh_vals))
        for name, r in series.items():
            rs = r[stress[1:len(r) + 1]] if len(r) >= stress.sum() else r
            print(f"{name:26s}: daily avg {rs.mean() * 100:+.3f}%  (full sample {r.mean() * 100:+.3f}%)")

    plt.figure(figsize=(11, 6))
    plt.plot(vals, label="SAC Allocation", color="black", linewidth=2.4, zorder=5)
    for s_name in STRATEGIES:
        plt.plot(indiv_curves[s_name][0], label=s_name, linewidth=1.3, alpha=0.85)
    plt.plot(bh_vals, label=f"{BENCHMARK_ASSET} Buy & Hold",
             color="crimson", linestyle="--", linewidth=2.0, zorder=4)
    plt.yscale("log")
    plt.legend(ncol=2, fontsize=9)
    plt.title(f"Equity curves ({d0.date()} ~ {d1.date()}, log scale, after costs)")
    plt.tight_layout()
    out = RESULTS_DIR / "equity.png"
    plt.savefig(out, dpi=120)
    print(f"[eval] Equity curve saved to {out}")


if __name__ == "__main__":
    main()
