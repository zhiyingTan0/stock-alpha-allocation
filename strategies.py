"""Strategy: 6 rule-based base strategies, each outputting target asset
weights (T, K, N) every day.

Key constraint: every signal uses only data available at that day's close.
Weights are set after the close and act on the NEXT day's returns, so there
is no look-ahead bias.
"""
import numpy as np
import pandas as pd

from config import (ASSETS, BENCHMARK_ASSET, CASH_IDX, STRATEGIES, IV_RV_RISK_ON,
                    IV_RV_DEFENSIVE, TARGET_VOL, TERM_INVERSION, VIX_STRESS)


RISK_ON_WEIGHTS = {
    "QQQ": 1.0,
}
DEFENSIVE_WEIGHTS = {
    "SGOV": 1.0,
}


def _trend(prices: pd.DataFrame) -> pd.DataFrame:
    """Time-series momentum: 120d winners get weight (excluding cash leg yield
    from competing with risky momentum), all-negative or 20d fade -> 100% SGOV,
    laddered via a 3-day EMA."""
    ret120 = np.log(prices / prices.shift(120))
    ret20 = np.log(prices / prices.shift(20))
    score = ret120.clip(lower=0)
    score[ret20 < 0] = 0.0
    score.iloc[:, CASH_IDX] = 0.0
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
    """Mean reversion: 20d dip in risky asset -> buy; recovered (>= 0) -> 100% SGOV."""
    ret20 = np.log(prices / prices.shift(20))
    score = (-ret20).clip(lower=0)
    score.iloc[:, CASH_IDX] = 0.0
    s = score.sum(axis=1)
    w = score.div(s, axis=0).fillna(0.0)
    all_pos = s <= 0
    w.loc[all_pos] = 0.0
    w.loc[all_pos, ASSETS[CASH_IDX]] = 1.0
    return w


def _risk_parity(log_rets: pd.DataFrame) -> pd.DataFrame:
    """Volatility-targeted risk budgeting for single risky asset + cash:
    scales QQQ exposure to TARGET_VOL (15% annualised), parking the rest in SGOV."""
    if len(ASSETS) == 2 and BENCHMARK_ASSET in log_rets.columns:
        ann_rv = log_rets[BENCHMARK_ASSET].rolling(20, min_periods=15).std() * np.sqrt(252)
        w_risk = (TARGET_VOL / ann_rv.clip(lower=0.05)).clip(0.0, 1.0).fillna(0.5)
        w = pd.DataFrame(0.0, index=log_rets.index, columns=ASSETS)
        w[BENCHMARK_ASSET] = w_risk
        w[ASSETS[CASH_IDX]] = 1.0 - w_risk
        return w
    rv = log_rets.rolling(20, min_periods=15).std()
    inv = 1.0 / rv.clip(lower=0.002)
    return inv.div(inv.sum(axis=1), axis=0)




def _defensive(macro: pd.DataFrame) -> pd.DataFrame:
    """Macro defensive rotation: high VIX, inverted curve, or IV-RV < 0
    -> defensive; low VIX -> growth/cyclical tilt; otherwise equal weight."""
    vix = macro["vix"]
    curve = macro["curve"]
    iv_rv = macro["iv_rv"] if "iv_rv" in macro else pd.Series(0.0, index=macro.index)
    w = pd.DataFrame(1.0 / len(ASSETS), index=macro.index, columns=ASSETS)
    stress = (vix > 25) | (curve < 0) | (iv_rv < 0)
    risk_on = vix < 15
    w.loc[stress] = 0.0
    for sym, wt in DEFENSIVE_WEIGHTS.items():
        w.loc[stress, sym] = wt
    w.loc[risk_on] = 0.0
    for sym, wt in RISK_ON_WEIGHTS.items():
        w.loc[risk_on, sym] = wt
    return w.fillna(1.0 / len(ASSETS))


def _vol_timing(prices: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """
    Vol-timing strategy: three states driven by the IV-RV edge(differnce of implied volitility and realised volatility), the VIX
    term structure and the VIX turn signal.  IV-RV can become wide at the beginning of a crash

    - risk-on: IV-RV is wide (> 5 vol points) and vol is falling or turning
      (VIX down over 5 days, or VIX fell > 1 point while QQQ held its 5d low).
      100% QQQ.
    - defensive: IV-RV < 0 (no edge), or the term structure is inverted
      (3M IV - VIX < -2), or VIX > 30. 100% SGOV.
    - middle (default): 50% QQQ / 50% SGOV.
    """
    vix = macro["vix"]
    iv_rv = macro["iv_rv"]
    slope = macro["term_slope"]
    vix_chg5 = macro["vix_chg5"]
    mkt = prices[BENCHMARK_ASSET]
    low5 = mkt.rolling(5, min_periods=3).min()
    turn = (vix_chg5 < -1.0) & (mkt >= low5)
    risk_on = (iv_rv > IV_RV_RISK_ON) & ((vix_chg5 < 0) | turn)
    defensive = (iv_rv < IV_RV_DEFENSIVE) | (slope < TERM_INVERSION) | (vix > VIX_STRESS)

    w = pd.DataFrame(0.0, index=macro.index, columns=ASSETS)
    # middle state: half growth/cyclical tilt, half cash
    for sym, wt in RISK_ON_WEIGHTS.items():
        w.loc[:, sym] = 0.5 * wt
    w.loc[:, "SGOV"] = 0.50
    # risk-on: full growth/cyclical tilt
    w.loc[risk_on] = 0.0
    for sym, wt in RISK_ON_WEIGHTS.items():
        w.loc[risk_on, sym] = wt
    # defensive
    w.loc[defensive] = 0.0
    for sym, wt in DEFENSIVE_WEIGHTS.items():
        w.loc[defensive, sym] = wt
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
