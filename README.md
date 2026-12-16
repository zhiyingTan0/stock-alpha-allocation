# Stock/ETF Adaptive Alpha Strategy Allocation

The RL agent does not allocate assets directly. It allocates across 7
rule-based base strategies, and the final asset weights are
Σ (strategy weight × that strategy's target weights).

## Model

SAC (Soft Actor-Critic) model is implemented here. The output is not simple buy/sell signal, but the weights of 6 different strategies.
The actor is the policy, Given a state, it outputs a distribution over actions (a Gaussian: mean + spread), and an action is sampled from it.
The critic is a value estimator, 2 q-network that predict the long-run reward of taking a given action in a given state. he actor improves by shifting toward actions the critic rates highly. The critic netwok improves by checking its predictionaginst actual rewards.
-- Design :maximum reward + entropy, keep exploring different strategies
-- 

## Quick start

```bash
pip install -r requirements.txt
python train.py --synthetic --timesteps 3000   # offline pipeline check
python evaluate.py --synthetic

python train.py --timesteps 50000              # quick real-data run
python train.py --timesteps 200000             # full run
python evaluate.py
```

## Files

| File | Role |
|---|---|
| `config.py` | Universe / strategy zoo / fees / penalties / SAC hyperparameters |
| `data.py` | Yahoo prices + FRED macro + feature engineering + cache |
| `strategies.py` | 7 base strategies, all using only data known at the close, no look-ahead |
| `env.py` | Strategy-weight env: action -> softmax -> strategy weights -> asset weights |
| `train.py` / `evaluate.py` | Training / evaluation (6 baselines + stress-day subset) |

## Universe (Macro Allocation: QQQ + SGOV)

QQQ (Nasdaq-100 macro equity exposure) + SGOV (0–3M T-bill cash leg, earns risk-free yield). Primary market benchmark: **QQQ Buy & Hold**.

## Strategy  (7)

- **trend**: 60d QQQ momentum with a 20d fade filter and 3-day EMA laddered entry/exit (`100% SGOV` when momentum fades).
- **fast_trend**: 20d / 50d moving-average crossover on QQQ (`100% QQQ` when `QQQ > SMA50` and `SMA20 > SMA50`, `50/50` when one holds, `100% SGOV` when both are below `SMA50`).
- **mean_reversion**: buys 20d QQQ dips (`100% QQQ`); self-exits to `100% SGOV` once the 20d return recovers to `>= 0`.
- **risk_parity**: 15% annualised volatility targeting on QQQ (`clip(0.15 / RV_20, 0, 1)`), parking the remainder in SGOV.
- **defensive**: VIX > 25, inverted curve, or IV−RV < 0 -> `100% SGOV`; VIX < 15 -> `100% QQQ`; `50% QQQ / 50% SGOV` otherwise.
- **vol_timing**: three states from macro S&P 500 vol signals: the IV−RV edge (`^VIX` minus `SPY` 20d RV), the VIX term structure (`VIX3M − VIX`), and the S&P 500 VIX turn signal (`100% QQQ` risk-on, `100% SGOV` defensive, or `50% QQQ / 50% SGOV` middle).
- **macro_regime**: cross-asset macro score across 4 pillars (10Y rate momentum, Oil 20d shock, HYG−IEF credit appetite, and Gold−QQQ flight-to-safety), mapping total score into `{0%, 25%, 50%, 75%, 100%} QQQ`.

The options 60% profit-take rule has no direct stock equivalent, so it maps
to dynamic profit-taking inside the strategies: trend exits when momentum
fades, mean_reversion exits when the dip recovers, vol_timing exits when the
vol edge closes. Exits follow the *cause* (regime normalised), not a fixed
profit number.

## State features (three layers)

- **QQQ technicals**: RSI, MACD, 20/60/120d momentum, 20d realised vol,
  distance from 52-week high, volume z-score (noisy technicals are omitted on SGOV cash).
- **Macro / regime**: VIX and its 252d percentile, 10Y yield, 10Y−2Y curve
  slope and its 20d change, 10Y 20d change, HY credit spread (FRED
  BAMLH0A0HYM2), USD 20d change, credit risk appetite (HYG−IEF 20d return gap),
  **Oil** (`USO` / Brent fallback: 20d/60d momentum & 20d realised vol), and
  **Gold** (`GLD` / `GC=F` fallback: 20d/60d momentum & 20d Gold−QQQ flight-to-safety gap).
- **Vol timing (macro S&P 500 volatility regime)**: S&P 500 20d realised vol (`spy_rv20`), S&P 500 IV−RV spread (`^VIX` minus `SPY` 20d realised vol) and its 252d percentile, VIX term-structure slope (`VIX3M − VIX`), 5d VIX change, a macro VIX-turn flag (`VIX` fell > 1pt while `SPY` held its 5d low), and `VVIX`.
- **Strategy momentum**: each base strategy's trailing 10d realised return,
  so the agent learns which strategy is working in the current regime.

## Windows (v3, shortened)

Trailing strategy returns 10d (was 20d), rolling Sortino 30d (was 60d),
training episode 90d (was 180d). IV percentile stays 252d — it is a slow
regime feature, not a trade-cycle window.

## Capital and the >100%/yr target — read this first

The allocator outputs weights (fractions), so capital is a scale factor:
dollar positions = weight × capital. The $60k CAD figure does not change
the model, only the position sizes.

>100%/yr on unleveraged ETFs is a hypothesis this project *tests*, not a
promise. QQQ's best years are ~50%, and every timing backtest in this
project so far has trailed buy-and-hold on return while winning on
drawdown. If the trained policy cannot clear 100% in the backtest, that is
a finding, not a bug: the honest output is the achievable return/drawdown
frontier, and the lever that would be needed to reach 100% (leverage or a
much larger risk budget) is stated, not assumed. There is no leverage in
v3. Research backtest only — not investment advice, no live orders, no
compliance issue (no real money is traded).

## Data sources

- ETF prices: Yahoo Finance (yfinance, adjusted) -> Nasdaq official API
  fallback (unadjusted) on failure.
- Macro: FRED direct CSV (DGS2/DGS10/T10Y2Y/BAMLH0A0HYM2/VIXCLS/DTWEXBGS/DCOILBRENTEU),
  Yahoo SPY/^VIX/^TNX/^FVX/^IRX/HYG/IEF/USO/CL=F/GLD/GC=F; ^VIX3M/^VVIX best-effort.
- First fetch takes ~2–4 minutes; results are cached in `data/cache/`.

## Honest notes

- SGOV adjusted prices already include its T-bill yield; prior to SGOV's
  2020-05-26 inception, the cash leg is backfilled with scaled BIL (1–3M T-bill ETF)
  so training covers all of 2020.
- Train/test split: train `2020-01-01` ~ `2024-12-31`; out-of-sample test from
  `2025-01-01` onward.
- The "best single strategy" baseline is picked on the training set only, so
  the test set is never used to choose a strategy.
- The random-weights baseline is a sanity check only; beating it is not a result.


## improvment
1. once strategy tends to converge, should not Gaussian anymore, take 1 single action for certain?
2. parameter tuning: ma should 20d, 50d, 60d etc. which one has the best performance
3. The mean reversion should not only post the correction but post strong upstrend
4. benchmark for evaluation should be that individual 7 strategies
5. improve the strategies to beat the other strategies