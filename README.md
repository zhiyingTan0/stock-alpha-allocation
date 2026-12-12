# Stock/ETF Adaptive Alpha Strategy Allocation — v3

The RL agent does not allocate assets directly. It allocates across 6
rule-based base strategies, and the final asset weights are
Σ (strategy weight × that strategy's target weights).

# Model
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
| `strategies.py` | 6 base strategies, all using only data known at the close, no look-ahead |
| `env.py` | Strategy-weight env: action -> softmax -> strategy weights -> asset weights |
| `train.py` / `evaluate.py` | Training / evaluation (6 baselines + stress-day subset) |

## Universe (7 wide ETFs, no single holding above 25%)

QQQ, BITO, SOXX, SPY, XLV, XLU, SGOV (cash leg, earns T-bill yield).
BITO is the one exception to the <25% rule: it is a bitcoin-futures ETF, so
its exposure is effectively 100% to one asset (bitcoin). It is kept because
it adds a distinct risk factor, but it is not a diversified holding.

## Strategy zoo (6)

- **trend**: 120d momentum winners, weighted by momentum. v3: laddered entry
  (glides toward its target weights over ~3 days via an EMA, so entries and
  exits are staggered) + fade filter (an asset whose 20d momentum turned
  negative is excluded even if 120d momentum is positive).
- **mean_reversion**: biggest 20d losers get the most weight; all up -> SGOV.
  Self-exits: once a 20d dip recovers to >= 0, its score drops to zero.
- **risk_parity**: weights inversely proportional to 20d realised vol.
- **defensive**: VIX > 25, inverted curve, or IV−RV < 0 -> XLV/XLU/SGOV;
  VIX < 15 -> growth tilt.
- **vol_timing** (new): three states from the IV−RV edge, the VIX term
  structure and the VIX turn signal. Risk-on when IV−RV > 5 and vol is
  falling/turning; defensive when IV−RV < 0, the term structure inverts, or
  VIX > 30; half risk / half cash otherwise.
- **equal_weight**: equal-weight anchor.

The options 60% profit-take rule has no direct stock equivalent, so it maps
to dynamic profit-taking inside the strategies: trend exits when momentum
fades, mean_reversion exits when the dip recovers, vol_timing exits when the
vol edge closes. Exits follow the *cause* (regime normalised), not a fixed
profit number.

## State features (three layers)

- **Per-ETF technicals**: RSI, MACD, 20/60/120d momentum, 20d realised vol,
  distance from 52-week high, volume z-score.
- **Macro / regime**: VIX and its 252d percentile, 10Y yield, 10Y−2Y curve
  slope and its 20d change, 10Y 20d change, HY credit spread (FRED
  BAMLH0A0HYM2), USD 20d change, credit risk appetite (HYG−IEF 20d return gap).
- **Vol timing (new)**: IV−RV spread (VIX minus SPY 20d realised vol) and
  its 252d percentile, VIX term-structure slope (VIX3M − VIX), 5d VIX change,
  a VIX-turn flag (VIX fell > 1pt while SPY held its 5d low), VVIX.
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
- Macro: FRED direct CSV (DGS2/DGS10/T10Y2Y/BAMLH0A0HYM2/VIXCLS/DTWEXBGS),
  Yahoo ^VIX/^TNX/^FVX/^IRX/HYG/IEF as backup; ^VIX3M/^VVIX best-effort.
- First fetch takes ~2–4 minutes; results are cached in `data/cache/`.

## Honest notes

- BITO is a bitcoin-futures ETF with roll drag, not spot BTC; SGOV adjusted
  prices already include its yield.
- Train/test split at 2023-12-31; the test set covers the 2024 bull market
  and the 2025 chop.
- The "best single strategy" baseline is picked on the training set only, so
  the test set is never used to choose a strategy.
- The random-weights baseline is a sanity check only; beating it is not a result.


## improvment
1. another fator: oil price, gold price, JPN interest rate
2. once strategy tends to converge, should not Gaussian anymore, take 1 single action for certain?