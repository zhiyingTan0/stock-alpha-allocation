"""Strategy: 7 rule-based base strategies, each outputting target asset
weights (W_qqq and W_sgov) every day.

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
    """Checks QQQ's 60-day log return (ret60) and 20-day log return (ret20). 
    Raw target is [1, 0] only when both ret60 > 0 and ret20 >= 0
    otherwise raw target is [0, 1]. Smooths raw weights with a 3-day EMA (alpha = 1/3) and re-normalizes."""
    ret60 = np.log(prices / prices.shift(60))
    ret20 = np.log(prices / prices.shift(20))
    score = ret60.clip(lower=0)
    score[ret20 < 0] = 0.0
    score.iloc[:, CASH_IDX] = 0.0
    s = score.sum(axis=1)
    w = score.div(s, axis=0).fillna(0.0)
    all_neg = s <= 0
    w.loc[all_neg] = 0.0
    w.loc[all_neg, ASSETS[CASH_IDX]] = 1.0
    # 0-> 0.33 -> 0.56 -> 0.7
    w = w.ewm(alpha=1 / 3, adjust=False).mean().fillna(0.0)
    tot = w.sum(axis=1)
    w = w.div(tot, axis=0).fillna(0.0)
    w.loc[tot <= 0, ASSETS[CASH_IDX]] = 1.0
    return w


def _mean_reversion(prices: pd.DataFrame) -> pd.DataFrame:
    """Mean reversion: 20d dip in risky asset QQQ (ret20<0)-> buy 
    recovered (>= 0) -> take profit and go 100% SGOV."""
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
        #annualized realised volatility of the risky asset (QQQ) over the past 20 days
        ann_rv = log_rets[BENCHMARK_ASSET].rolling(20, min_periods=15).std() * np.sqrt(252)
        #w_qqq = clip(TARGET_VOL / ann_rv, 0.0, 1.0) where ann_rv = realised vol of QQQ over past 20 days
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
    -> defensive; low VIX -> growth/cyclical tilt; otherwise equal weight.
    low VIX < 15 purely QQQ
    high VIX >= 25, curve <- and IV-RV< 0 purely SGOV
    neutral macro -> half half"""
    vix = macro["vix"]
    # 10Y-2Y yield curve
    curve = macro["curve"]
    iv_rv = macro["iv_rv"] if "iv_rv" in macro else pd.Series(0.0, index=macro.index)
    w = pd.DataFrame(1.0 / len(ASSETS), index=macro.index, columns=ASSETS)
    # curve < 0 means inverted yield curve (10Y < 2Y), iv_rv < 0 means implied vol < realised vol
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
    Vol-timing strategy: three states driven by macro S&P 500 vol signals:
    the S&P 500 IV-RV edge (VIX minus SPY 20d realised vol),
    the VIX term structure (VIX3M - VIX), and the S&P 500 VIX turn signal.
    IV-RV can become wide at the beginning of a crash

    - risk-on: IV-RV is wide (> 5 vol points) and vol is falling or turning
      (VIX down over 5 days, or VIX fell > 1 point while SPY held its 5d low).
      100% QQQ -> about to bounce uptrend
    - defensive: IV-RV < 0 (no edge), or the term structure is inverted
      (VIX3M - VIX < -2), or VIX > 30. -> about to crash, 100% SGOV.
    - middle (default): 50% QQQ / 50% SGOV.
    """
    vix = macro["vix"]
    iv_rv = macro["iv_rv"]
    # S&P 500 term structure slope = VIX3M minus VIX
    slope = macro["term_slope"]
    vix_chg5 = macro["vix_chg5"]
    # S&P 500 VIX turn signal: VIX fell > 1 point while SPY held its 5-day low
    if "turn" in macro:
        turn = macro["turn"] > 0.5
    else:
        mkt = prices[BENCHMARK_ASSET]
        turn = (vix_chg5 < -1.0) & (mkt >= mkt.rolling(5, min_periods=3).min())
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


def _fast_trend(prices: pd.DataFrame) -> pd.DataFrame:
    """Fast/medium moving-average crossover (SMA20 vs SMA50 on QQQ):
    - Confirmed uptrend (QQQ > SMA50 and SMA20 > SMA50) -> 100% QQQ
    - Early recovery or mild pullback (only one of the two holds) -> 50% QQQ / 50% SGOV
    - Confirmed downtrend (QQQ <= SMA50 and SMA20 <= SMA50) -> 100% SGOV
    """
    mkt = prices[BENCHMARK_ASSET]
    sma20 = mkt.rolling(20, min_periods=15).mean()
    sma50 = mkt.rolling(50, min_periods=35).mean()
    above50 = (mkt > sma50).astype(float)
    cross = (sma20 > sma50).astype(float)
    w_risk = (0.5 * (above50 + cross)).fillna(0.5)
    w = pd.DataFrame(0.0, index=prices.index, columns=ASSETS)
    w[BENCHMARK_ASSET] = w_risk
    w[ASSETS[CASH_IDX]] = 1.0 - w_risk
    return w


def _macro_regime(macro: pd.DataFrame) -> pd.DataFrame:
    """Cross-asset macro regime strategy scoring 4 macro pillars for QQQ
    (10Y rate momentum, Oil inflation/demand shock, HYG-IEF credit appetite,
    and Gold-QQQ flight-to-safety). Maps total score to {0%, 25%, 50%, 75%, 100%} QQQ.
    """
    idx = macro.index
    #rate, oil, gold and credit
    tnx_chg20 = macro["tnx_chg20"] if "tnx_chg20" in macro else pd.Series(0.0, index=idx)
    oil_mom20 = macro["oil_mom20"] if "oil_mom20" in macro else pd.Series(0.0, index=idx)
    hyg_ief_20 = macro["hyg_ief_20"] if "hyg_ief_20" in macro else pd.Series(0.0, index=idx)
    gold_qqq_20 = macro["gold_qqq_20"] if "gold_qqq_20" in macro else pd.Series(0.0, index=idx)

    # 1. Rate momentum: falling yields/stable (+1) -> bullish vs 10Y yield spiking > +25bps in 20d (-1) -> bearish
    s_rate = np.where(tnx_chg20 < 0.0, 1.0, np.where(tnx_chg20 > 0.25, -1.0, 0.0))
    # 2. Oil shock: calm oil (+1) vs >+12% inflation spike (bearish) or <-20% demand crash (-1) -> bearish
    # moderate oil price moves (-10% ~ +8%) -> bullish
    s_oil = np.where(
        (oil_mom20 > 0.12) | (oil_mom20 < -0.20), -1.0,
        np.where((oil_mom20 >= -0.10) & (oil_mom20 <= 0.08), 1.0, 0.0),
    )
    # 3. Credit risk appetite: HYG beating IEF (+1) vs HYG lagging IEF by >1% (-1)
    #junk bond beating treasuries by >0.5% -> risk on bullish
    # junk bond price lagging by >1% -> bearish
    s_credit = np.where(hyg_ief_20 > 0.005, 1.0, np.where(hyg_ief_20 < -0.01, -1.0, 0.0))
    # 4. Flight to safety: QQQ leading Gold (+1) vs Gold beating QQQ by >5% in 20d (-1)
    s_gold = np.where(gold_qqq_20 < 0.0, 1.0, np.where(gold_qqq_20 > 0.05, -1.0, 0.0))

    total_score = pd.Series(s_rate + s_oil + s_credit + s_gold, index=idx)
    w_risk = ((total_score + 2.0) / 4.0).clip(0.0, 1.0).fillna(0.5)
    w = pd.DataFrame(0.0, index=idx, columns=ASSETS)
    w[BENCHMARK_ASSET] = w_risk
    w[ASSETS[CASH_IDX]] = 1.0 - w_risk
    return w


def compute_strategy_weights(prices: pd.DataFrame, macro: pd.DataFrame) -> np.ndarray:
    """Returns a (T, K, N) array, in STRATEGIES order."""
    log_rets = np.log(prices / prices.shift(1))
    parts = {
        "trend": _trend(prices),
        "fast_trend": _fast_trend(prices),
        "mean_reversion": _mean_reversion(prices),
        "risk_parity": _risk_parity(log_rets),
        "defensive": _defensive(macro),
        "vol_timing": _vol_timing(prices, macro),
        "macro_regime": _macro_regime(macro),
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
