"""v3 config: stock/ETF Adaptive Alpha Strategy Allocation.

Changes vs v2 (2026-12-08, from winnie's feedback):
- Product is stocks/ETFs again (the November options version is dropped).
- Universe: macro-level allocation between QQQ (growth/market index) and SGOV (0-3M T-bill cash leg), benchmarked against QQQ Buy & Hold.
- Macro state includes Oil (USO / Brent fallback) and Gold (GLD / GC=F fallback), plus ^VXN (Nasdaq-100 IV) for QQQ IV-RV timing.
- Shorter windows: strategy trailing returns 20d -> 10d, rolling Sortino
  60d -> 30d, episode 180d -> 90d.
- New vol_timing strategy plus IV-RV / term-structure / VIX-divergence
  features (the timing ideas from the November discussion).
- Trend strategy now ladders in (EMA glide toward its target weights) and
  filters out fading momentum; defensive now also triggers on IV-RV < 0.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "cache"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
for _d in (DATA_DIR, MODEL_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- Universe: QQQ + SGOV cash leg ----------------
# QQQ = Nasdaq-100 macro equity exposure; SGOV = 0-3M T-bills (cash leg)
ASSETS = ["QQQ", "SGOV"]
N_ASSETS = len(ASSETS)
CASH_IDX = ASSETS.index("SGOV")
BENCHMARK_ASSET = "QQQ"
TARGET_VOL = 0.15  # 15% annualised target vol for the risk_parity (vol-target) sleeve

# ---------------- Strategy: the RL allocates across these 7 ----------------
STRATEGIES = ["trend", "fast_trend", "mean_reversion", "risk_parity",
              "defensive", "vol_timing", "macro_regime"]
N_STRAT = len(STRATEGIES)

# Macro tickers (Yahoo; FRED series in data.py)
# VIX, 10Y/5Y/3M Treasury yields, HYG/IEF credit, US Dollar (DXY), Oil (USO/CL=F), Gold (GLD/GC=F)
MACRO_TICKERS = ["^VIX", "^TNX", "^FVX", "^IRX", "HYG", "IEF", "DX-Y.NYB",
                 "USO", "CL=F", "GLD", "GC=F"]
# Best-effort vol tickers (^VXN = Nasdaq-100 IV for QQQ; ^VIX3M / ^VVIX = vol curve/vol-of-vol)
VOL_TICKERS = ["^VXN", "^VIX3M", "^VVIX"]

WARMUP_START = "2019-06-01" # pre-2020 history so 120d rolling features are ready on 2020-01-02
START_DATE = "2020-01-01"   # training data start
TRAIN_END = "2024-12-31"    # training data end (2020-01-01 ~ 2024-12-31)
TEST_START = "2025-01-01"   # out-of-sample test start (2025-01-01+)
EPISODE_LEN = 90             # training episode length (days)

# ---------------- Fees and penalties ----------------
FEE = 0.0002                  # ETF bid-ask proxy, ~2bps (liquid ETFs are cheaper)
TURNOVER_PENALTY_SCALE = 2.0  # turnover penalty multiplier in the reward
DD_THRESHOLD = 0.10           # drawdown beyond 10% starts being penalised
DD_PENALTY_SCALE = 10.0
SORTINO_WINDOW = 30           # rolling Sortino window (days)
TRAILING_WINDOW = 10          # trailing strategy-return window (days)
REWARD_CLIP = 5.0

# ---------------- vol_timing / defensive thresholds (vol points) ----------------
IV_RV_RISK_ON = 5.0     # IV minus realised vol above this = wide edge, favour risk
IV_RV_DEFENSIVE = 0.0   # IV minus realised vol below this = no edge, go defensive
TERM_INVERSION = -2.0   # 3M IV minus spot VIX below this = vol curve inverted
VIX_STRESS = 30.0

# ---------------- SAC ----------------
SAC_CONFIG = dict(
    policy="MlpPolicy",
    policy_kwargs=dict(net_arch=[256, 256]),
    learning_rate=3e-4,
    buffer_size=100_000,
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    learning_starts=2_000,
    ent_coef="auto",
    verbose=1,
)
N_ENVS = 4
DEFAULT_TIMESTEPS = 200_000
SEED = 42
