"""Training entrypoint.

    python train.py [--timesteps 200000] [--synthetic] [--refresh-data]
"""
import argparse

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import DEFAULT_TIMESTEPS, MODEL_DIR, N_ENVS, SAC_CONFIG, SEED
from data import build_dataset, train_test_split
from env import StrategyAllocEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--refresh-data", action="store_true")
    args = ap.parse_args()

    df, feature_cols, ret_cols, strat_w = build_dataset(
        refresh=args.refresh_data, synthetic=args.synthetic)
    (train_df, train_w), (test_df, test_w) = train_test_split(df, strat_w)
    print(f"[train] Train {train_df.index[0].date()} ~ {train_df.index[-1].date()} "
          f"({len(train_df)} days) | Test {len(test_df)} days | Features {len(feature_cols)} dims")

    def make_env(rank: int):
        def _f():
            return StrategyAllocEnv(train_df, feature_cols, ret_cols, train_w,
                                    random_start=True, seed=SEED + rank)
        return _f

    venv = DummyVecEnv([make_env(i) for i in range(N_ENVS)])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)

    model = SAC(env=venv, seed=SEED, **SAC_CONFIG)
    #train the model in one step 
    model.learn(total_timesteps=args.timesteps)

    model.save(str(MODEL_DIR / "sac_alpha_alloc.zip"))
    venv.save(str(MODEL_DIR / "vecnormalize.pkl"))
    print(f"[train] Done. Model saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
