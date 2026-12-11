"""Strategy zoo: 6 rule-based base strategies, each outputting target asset
weights (T, K, N) every day.

Key constraint: every signal uses only data available at that day's close.
Weights are set after the close and act on the NEXT day's returns, so there
is no look-ahead bias.

v3 changes vs v2:
- trend: laddered entry (weights ramp over 3 days instead of jumping to full
  size at once) + a fade filter (an asset whose 20d momentum turned negative
  gets zero weight even if its 120d momentum is still positive). This is the
  stock-market analogue of "scale into the spike, don't chase a fading move".
- defensive: now also triggers when IV-RV < 0 (options are cheap relative to
  realised chaos, so there is no edge in holding risk).
- vol_timing (NEW): the timing strategy from the November discussion. It reads
  the IV-RV edge, the VIX term structure and the VIX turn signal, and moves
  between three states: risk-on (growth tilt), middle (half risk / half cash)
  and defensive. Exits are driven by the vol regime normalising, not by a
  fixed profit number -- the stock analogue of "exit on the cause, not the
  effect" (the 60% close rule for options maps to dynamic profit-taking here:
  mean_reversion self-exits when its 20d dip has recovered, trend exits when
  momentum fades, vol_timing exits when the vol edge closes).
"""
import numpy as np
import pandas as pd

from config import (ASSETS, CASH_IDX, STRATEGIES, IV_RV_RISK_ON,
                    IV_RV_DEFENSIVE, TERM_INVERSION, VIX_STRESS)


def _trend(prices: pd.DataFrame) -> pd.DataFrame:
    """Time-series momentum: 120d winners get weight, all-negative -> SGOV.

    Two v3 additions: (1) fade filter -- an asset whose 20d momentum is
    negative is excluded even if its 120d momentum is positive; (2) ladder
    -- the strategy glides toward its target weights (EMA, alpha=1/3) instead
    of jumping to full size on the signal day, so entries and exits are
    staggered over ~3 days and whipsaw is reduced. Weights always sum to 1
    (a plain rolling mean of the weights would NOT preserve the sum -- it
    silently destroys the cash leg, which is the bug this replaces).
    """
    ret120 = np.log(prices / prices.shift(120))
    ret20 = np.log(prices / prices.shift(20))
    score = ret120.clip(lower=0)
    score[ret20 < 0] = 0.0
    s = score.sum(axis=1)
    w = score.div(s, axis=0).fillna(0.0)
    all_neg = s <= 0
    w.loc[all_neg] = 0.0
    w.loc[all_neg, ASSETS[CASH_IDX]] = 1.0
    w = w.ewm(alpha=1 / 3, adjust=False).mean().fillna(0.0)
    tot = w.sum(axis=1)
    w = w.div(tot, axis=0).fillna(0.0)
    w.loc[tot <= 0, ASSETS[CASH_IDX]] = 1.0
    return w


def _mean_reversion(prices: pd.DataFrame) -> pd.DataFrame:
    """Mean reversion: the biggest 20d losers get the most weight; all up
    -> 100% SGOV. Self-exits: once an asset's 20d return recovers to >= 0,
    its score drops to zero, so the strategy takes profit automatically."""
    ret20 = np.log(prices / prices.shift(20))
    score = (-ret20).clip(lower=0)
    s = score.sum(axis=1)
    w = score.div(s, axis=0).fillna(0.0)
    all_pos = s <= 0
    w.loc[all_pos] = 0.0
    w.loc[all_pos, ASSETS[CASH_IDX]] = 1.0
    return w


def _risk_parity(log_rets: pd.DataFrame) -> pd.DataFrame:
    """Risk parity: weights inversely proportional to 20d realised vol, with
    a vol floor so the SGOV weight cannot explode."""
    rv = log_rets.rolling(20, min_periods=15).std()
    inv = 1.0 / rv.clip(lower=0.002)
    return inv.div(inv.sum(axis=1), axis=0)


def _defensive(macro: pd.DataFrame) -> pd.DataFrame:
    """Macro defensive rotation: high VIX, inverted curve, or IV-RV < 0
    -> defensive; low VIX -> growth tilt; otherwise equal weight."""
    vix = macro["vix"]
    curve = macro["curve"]
    iv_rv = macro["iv_rv"] if "iv_rv" in macro else pd.Series(0.0, index=macro.index)
    w = pd.DataFrame(1.0 / len(ASSETS), index=macro.index, columns=ASSETS)
    stress = (vix > 25) | (curve < 0) | (iv_rv < 0)
    risk_on = vix < 15
    w.loc[stress] = 0.0
    w.loc[stress, "XLV"] = 0.15
    w.loc[stress, "XLU"] = 0.25
    w.loc[stress, "SGOV"] = 0.60
    w.loc[risk_on] = 0.0
    w.loc[risk_on, "QQQ"] = 0.35
    w.loc[risk_on, "BITO"] = 0.10
    w.loc[risk_on, "SOXX"] = 0.25
    w.loc[risk_on, "SPY"] = 0.20
    w.loc[risk_on, "XLV"] = 0.05
    w.loc[risk_on, "XLU"] = 0.05
    return w.fillna(1.0 / len(ASSETS))


def _vol_timing(prices: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Vol-timing strategy: three states driven by the IV-RV edge, the VIX
    term structure and the VIX turn signal.

    - risk-on: IV-RV is wide (> 5 vol points) AND vol is falling or turning
      (VIX down over 5 days, or VIX fell > 1 point while SPY held its 5d low).
      Full growth tilt.
    - defensive: IV-RV < 0 (no edge), or the term structure is inverted
      (3M IV - VIX < -2), or VIX > 30. Same defensive mix as _defensive.
    - middle (default): half the growth tilt, half cash.
    """
    vix = macro["vix"]
    iv_rv = macro["iv_rv"]
    slope = macro["term_slope"]
    vix_chg5 = macro["vix_chg5"]
    spy = prices["SPY"]
    low5 = spy.rolling(5, min_periods=3).min()
    turn = (vix_chg5 < -1.0) & (spy >= low5)
    risk_on = (iv_rv > IV_RV_RISK_ON) & ((vix_chg5 < 0) | turn)
    defensive = (iv_rv < IV_RV_DEFENSIVE) | (slope < TERM_INVERSION) | (vix > VIX_STRESS)

    w = pd.DataFrame(0.0, index=macro.index, columns=ASSETS)
    # middle state: half growth tilt, half cash
    w.loc[:, "QQQ"] = 0.175
    w.loc[:, "SOXX"] = 0.125
    w.loc[:, "SPY"] = 0.10
    w.loc[:, "BITO"] = 0.05
    w.loc[:, "XLV"] = 0.025
    w.loc[:, "XLU"] = 0.025
    w.loc[:, "SGOV"] = 0.50
    # risk-on: full growth tilt
    w.loc[risk_on] = 0.0
    w.loc[risk_on, "QQQ"] = 0.35
    w.loc[risk_on, "SOXX"] = 0.25
    w.loc[risk_on, "SPY"] = 0.20
    w.loc[risk_on, "BITO"] = 0.10
    w.loc[risk_on, "XLV"] = 0.05
    w.loc[risk_on, "XLU"] = 0.05
    # defensive
    w.loc[defensive] = 0.0
    w.loc[defensive, "XLV"] = 0.15
    w.loc[defensive, "XLU"] = 0.25
    w.loc[defensive, "SGOV"] = 0.60
    return w.fillna(0.0)


def _equal_weight(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(1.0 / len(ASSETS), index=index, columns=ASSETS)


def compute_strategy_weights(prices: pd.DataFrame, macro: pd.DataFrame) -> np.ndarray:
    """Returns a (T, K, N) array, in STRATEGIES order."""
    log_rets = np.log(prices / prices.shift(1))
    parts = {
        "trend": _trend(prices),
        "mean_reversion": _mean_reversion(prices),
        "risk_parity": _risk_parity(log_rets),
        "defensive": _defensive(macro),
        "vol_timing": _vol_timing(prices, macro),
        "equal_weight": _equal_weight(prices.index),
    }
    arr = np.stack([parts[s].loc[prices.index, ASSETS].to_numpy()
                    for s in STRATEGIES], axis=1)
    return arr


def strategy_trailing_returns(strat_w: np.ndarray, log_rets: np.ndarray,
                              window: int = 10) -> np.ndarray:
    """Each strategy's realised history (T, K).

    A strategy's weights set after the t-1 close act on day t's return, so
    strat_ret[t] = strat_w[t-1] @ log_ret[t]; then take the trailing
    `window`-day mean as the state feature for day t.
    """
    T, K, _ = strat_w.shape
    strat_ret = np.full((T, K), np.nan)
    strat_ret[1:] = np.einsum("tkn,tn->tk", strat_w[:-1], log_rets[1:])
    out = np.full((T, K), np.nan)
    for k in range(K):
        s = pd.Series(strat_ret[:, k])
        out[:, k] = s.rolling(window, min_periods=5).mean().to_numpy()
    return out
