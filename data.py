"""Data layer: ETF prices (Yahoo, Nasdaq fallback) + macro (FRED CSV, Yahoo
fallback) -> feature engineering.

All free, no API key. Fetches are cached in data/cache/.
`--synthetic` mode runs the full pipeline offline (verifies the code, draws
no conclusions).

- Strategy trailing returns use the 10d window (was 20d).
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import requests

from config import (
    ASSETS,
    BENCHMARK_ASSET,
    CASH_IDX,
    DATA_DIR,
    MACRO_TICKERS,
    START_DATE,
    STRATEGIES,
    TEST_START,
    TRAILING_WINDOW,
    TRAIN_END,
    VOL_TICKERS,
    WARMUP_START,
)
from strategies import compute_strategy_weights, strategy_trailing_returns

UA = {"User-Agent": "Mozilla/5.0 (semester project)"}
FRED_SERIES = ["DGS2", "DGS10", "T10Y2Y", "BAMLH0A0HYM2", "VIXCLS", "DTWEXBGS", "DCOILBRENTEU"]


def _get(url, params=None, timeout=25):
    r = requests.get(url, params=params, timeout=timeout, headers=UA)
    r.raise_for_status()
    return r


# ================= 1. ETF prices =================
def _yf_prices(tickers, start: str = WARMUP_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (closes, volumes), both DataFrames."""
    import yfinance as yf
    data = yf.download(tickers, start=start, auto_adjust=True,
                       progress=False, threads=True)
    if data.empty:
        raise RuntimeError("yfinance returned empty data")
    if isinstance(data.columns, pd.MultiIndex):
        closes = data["Close"]
        vols = data["Volume"]
    else:  # single-ticker degenerate case
        closes = data[["Close"]].rename(columns={"Close": tickers[0]})
        vols = data[["Volume"]].rename(columns={"Volume": tickers[0]})
    closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
    vols.index = closes.index
    return closes, vols


def _nasdaq_price(sym: str, start: str = WARMUP_START) -> pd.Series:
    """Nasdaq official history endpoint, fallback: returns close prices
    (unadjusted, fallback only)."""
    url = f"https://api.nasdaq.com/api/quote/{sym}/historical"
    rows, frm = [], start
    for _ in range(10):  # Nasdaq caps at ~9999 rows per call; one call is enough
        j = _get(url, {"assetclass": "etf", "fromdate": frm, "limit": 9999}).json()
        batch = j["data"]["tradesTable"]["rows"]
        if not batch:
            break
        rows += batch
        if len(batch) < 9999:
            break
        frm = batch[-1]["date"]  # rarely reached in practice
    s = pd.Series({pd.to_datetime(r["date"]).normalize(): float(r["close"].replace(",", ""))
                   for r in rows}).sort_index()
    return s


def _backfill_sgov(closes: pd.DataFrame, vols: pd.DataFrame,
                   bil_close: pd.Series | None, bil_vol: pd.Series | None) -> None:
    """SGOV launched 2020-05-26; splice scaled BIL (1-3M T-bill ETF) prior to
    SGOV's inception so 2020-01-01+ training data has a continuous T-bill leg."""
    if "SGOV" not in closes.columns:
        return
    first_valid = closes["SGOV"].first_valid_index()
    if first_valid is None:
        return
    pre = closes.index < first_valid
    if not pre.any():
        return
    if bil_close is not None and bil_close.notna().any():
        bc = bil_close.reindex(closes.index).ffill().bfill()
        anchor = bc.loc[first_valid]
        if pd.notna(anchor) and anchor > 0:
            closes.loc[pre, "SGOV"] = bc.loc[pre] * (closes.loc[first_valid, "SGOV"] / anchor)
        else:
            closes.loc[pre, "SGOV"] = closes.loc[first_valid, "SGOV"]
    else:
        closes.loc[pre, "SGOV"] = closes.loc[first_valid, "SGOV"]

    if "SGOV" in vols.columns and vols["SGOV"].notna().any():
        sgov_med = float(vols["SGOV"].dropna().iloc[:60].median())
        if bil_vol is not None and bil_vol.notna().any():
            bv = bil_vol.reindex(vols.index).ffill().bfill()
            bil_med = float(bv.loc[pre].dropna().median()) if bv.loc[pre].notna().any() else 0.0
            scale = (sgov_med / bil_med) if bil_med > 0 else 1.0
            vols.loc[pre, "SGOV"] = bv.loc[pre] * scale
        else:
            vols.loc[pre, "SGOV"] = sgov_med


def fetch_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Yahoo first; on failure fall back to Nasdaq per ticker."""
    extra = ["BIL"] if "SGOV" in ASSETS and "BIL" not in ASSETS else []
    tickers = ASSETS + extra + MACRO_TICKERS
    try:
        closes, vols = _yf_prices(tickers)
        have = [t for t in ASSETS if t in closes.columns and closes[t].notna().sum() > 200]
        if len(have) == len(ASSETS):
            etf_closes = closes[ASSETS].copy()
            etf_vols = vols[ASSETS].copy()
            _backfill_sgov(
                etf_closes,
                etf_vols,
                closes["BIL"] if "BIL" in closes.columns else None,
                vols["BIL"] if "BIL" in vols.columns else None,
            )
            print(f"[data] ETF prices <- Yahoo ({len(etf_closes)} days)")
            return etf_closes, etf_vols
        print(f"[data] Yahoo missing {set(ASSETS) - set(have)}, patching with Nasdaq")
    except Exception as e:  # noqa: BLE001
        print(f"[data] Yahoo failed ({str(e)[:60]}), switching to Nasdaq")
    closes, vols = {}, {}
    for sym in ASSETS:
        s = _nasdaq_price(sym)
        closes[sym] = s
        vols[sym] = pd.Series(np.nan, index=s.index)
        time.sleep(0.3)
    bil_c = None
    if "SGOV" in ASSETS:
        try:
            bil_c = _nasdaq_price("BIL")
        except Exception:  # noqa: BLE001
            bil_c = None
    etf_closes = pd.DataFrame(closes).sort_index()
    etf_vols = pd.DataFrame(vols).sort_index()
    _backfill_sgov(etf_closes, etf_vols, bil_c, None)
    print("[data] ETF prices <- Nasdaq (fallback, unadjusted)")
    return etf_closes, etf_vols


# ================= 2. Macro =================
def fetch_fred(series: str) -> pd.Series:
    j = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}").text
    lines = [ln.split(",") for ln in j.strip().splitlines()[1:] if ln]
    s = pd.Series({pd.to_datetime(d).normalize(): (np.nan if v.strip() == "." else float(v))
                   for d, v in lines})
    return s.sort_index()


def fetch_macro(price_index: pd.Index) -> pd.DataFrame:
    """Raw macro series: FRED first, Yahoo as backup; aligned to trading
    days and forward-filled."""
    out = {}
    try:
        closes, _ = _yf_prices(MACRO_TICKERS)
        yh = closes
    except Exception:  # noqa: BLE001
        yh = pd.DataFrame()
    fred = {}
    for s in FRED_SERIES:
        try:
            fred[s] = fetch_fred(s)
        except Exception:  # noqa: BLE001
            pass
    out["vix"] = yh["^VIX"] if "^VIX" in yh else fred.get("VIXCLS")
    # SPY macro index price (used strictly for S&P 500 macro realised vol & turn signal, not traded)
    if "SPY" in yh and yh["SPY"].notna().sum() > 200:
        out["spy"] = yh["SPY"]
    else:
        try:
            out["spy"] = _nasdaq_price("SPY")
        except Exception:  # noqa: BLE001
            out["spy"] = None
    # 10y us treasury yield (real time data)
    out["tnx"] = yh["^TNX"] if "^TNX" in yh else fred.get("DGS10")
    out["dgs2"] = fred.get("DGS2")
    # 10Y us market yield (daily data)
    out["dgs10"] = fred.get("DGS10")
    out["hy"] = fred.get("BAMLH0A0HYM2")
    out["dxy"] = yh["DX-Y.NYB"] if "DX-Y.NYB" in yh else fred.get("DTWEXBGS")
    out["hyg"] = yh["HYG"] if "HYG" in yh else None
    out["ief"] = yh["IEF"] if "IEF" in yh else None
    out["fvx"] = yh["^FVX"] if "^FVX" in yh else None
    # Oil: USO ETF first (strictly positive across April 2020 & aligned to 4pm ET),
    # FRED Brent crude or CL=F as fallback.
    if "USO" in yh and yh["USO"].notna().sum() > 200:
        out["oil"] = yh["USO"]
    elif "DCOILBRENTEU" in fred and fred["DCOILBRENTEU"].notna().sum() > 200:
        out["oil"] = fred["DCOILBRENTEU"]
    elif "CL=F" in yh:
        out["oil"] = yh["CL=F"].where(yh["CL=F"] > 0)
    else:
        out["oil"] = None
    # Gold: GLD ETF first (aligned to 4pm ET), GC=F futures as fallback.
    if "GLD" in yh and yh["GLD"].notna().sum() > 200:
        out["gold"] = yh["GLD"]
    elif "GC=F" in yh:
        out["gold"] = yh["GC=F"].where(yh["GC=F"] > 0)
    else:
        out["gold"] = None
    # Best-effort S&P 500 vol-curve / vol-of-vol tickers; missing -> neutral features downstream.
    try:
        vcloses, _ = _yf_prices(VOL_TICKERS)
        out["vix3m"] = vcloses["^VIX3M"] if "^VIX3M" in vcloses else None
        out["vvix"] = vcloses["^VVIX"] if "^VVIX" in vcloses else None
    except Exception:  # noqa: BLE001
        out["vix3m"], out["vvix"] = None, None
    df = pd.DataFrame(out)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.reindex(price_index).ffill()
    return df


# ================= 3. Features =================
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    ru = up.ewm(alpha=1 / n, adjust=False).mean()
    rd = dn.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ru / (rd + 1e-12))


def macd_hist(close: pd.Series) -> pd.Series:
    m = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return (m - m.ewm(span=9, adjust=False).mean()) / close * 100


def zscore(s: pd.Series, n: int = 20) -> pd.Series:
    return (s - s.rolling(n).mean()) / (s.rolling(n).std() + 1e-12)


def build_from_prices(prices: pd.DataFrame, volumes: pd.DataFrame,
                      macro: pd.DataFrame, start_date: str = START_DATE):
    """Assemble features + returns + strategy-weight matrix from raw
    prices/volumes/macro, then trim pre-START_DATE warmup rows."""
    prices = prices.ffill()  # fill missing days with the last close, so one
    volumes = volumes.ffill()  # missing day cannot poison a rolling window
    log_rets = np.log(prices / prices.shift(1))
    feats, rets = {}, {}
    for a in ASSETS:
        c = prices[a]
        lr = log_rets[a]
        rets[f"{a}_ret"] = lr
        if a == ASSETS[CASH_IDX]:
            continue  # skip noisy technicals on the SGOV T-bill cash staircase
        feats[f"{a}_rsi"] = rsi(c) / 100 - 0.5
        feats[f"{a}_macd"] = macd_hist(c).clip(-2, 2)
        feats[f"{a}_mom20"] = lr.rolling(20, min_periods=15).sum().clip(-0.5, 0.5)
        feats[f"{a}_mom60"] = lr.rolling(60, min_periods=40).sum().clip(-1, 1)
        feats[f"{a}_mom120"] = lr.rolling(120, min_periods=80).sum().clip(-1.5, 1.5)
        feats[f"{a}_rv20"] = lr.rolling(20, min_periods=15).std().clip(0, 0.1)
        feats[f"{a}_dist52"] = (c / c.rolling(252, min_periods=20).max() - 1).clip(-0.6, 0.2)
        volz = zscore(np.log(volumes[a] + 1)) if volumes[a].notna().any() else pd.Series(0.0, index=prices.index)
        feats[f"{a}_volz"] = volz.fillna(0.0).clip(-4, 4)

    # ---- Macro features (rates, credit, USD, Oil, Gold) ----
    vix = macro["vix"]
    feats["vix"] = vix.clip(5, 80) / 100
    feats["vix_pct"] = vix.rolling(252, min_periods=20).rank(pct=True).fillna(0.5)
    feats["tnx"] = macro["tnx"].clip(0, 8) / 10
    #curve indicates the yield curve slope (10Y-2Y): inverted curve < 0
    if macro["dgs10"].notna().any() and macro["dgs2"].notna().any():
        curve = macro["dgs10"] - macro["dgs2"]
    else:  # fall back to a 10Y-2Y proxy
        curve = macro["tnx"] - macro["fvx"]
    feats["curve"] = curve.clip(-2, 4) / 2
    feats["curve_chg20"] = (curve - curve.shift(20)).clip(-1, 1)
    tnx_chg20_raw = macro["tnx"] - macro["tnx"].shift(20)
    feats["tnx_chg20"] = tnx_chg20_raw.clip(-1.5, 1.5) / 2
    feats["hy_spread"] = macro["hy"].fillna(4.0).clip(2, 12) / 10
    feats["dxy_chg20"] = np.log(macro["dxy"] / macro["dxy"].shift(20)).clip(-0.1, 0.1) * 10
    if "hyg" in macro and "ief" in macro and macro["hyg"].notna().any() and macro["ief"].notna().any():
        hyg_ief_raw = np.log(macro["hyg"] / macro["hyg"].shift(20)) - np.log(macro["ief"] / macro["ief"].shift(20))
        feats["hyg_ief"] = hyg_ief_raw.clip(-0.2, 0.2) * 5
    else:
        hyg_ief_raw = pd.Series(0.0, index=prices.index)
        feats["hyg_ief"] = 0.0

    # Oil features (inflation / energy-supply shock regime)
    if "oil" in macro and macro["oil"].notna().any():
        oil = macro["oil"].where(macro["oil"] > 0).ffill().bfill()
        oil_lr = np.log(oil / oil.shift(1))
        oil_mom20_raw = oil_lr.rolling(20, min_periods=15).sum()
        feats["oil_mom20"] = oil_mom20_raw.clip(-0.4, 0.4) * 2.5
        feats["oil_mom60"] = oil_lr.rolling(60, min_periods=40).sum().clip(-0.6, 0.6) * 1.5
        feats["oil_rv20"] = oil_lr.rolling(20, min_periods=15).std().clip(0.0, 0.08) * 10
    else:
        oil_mom20_raw = pd.Series(0.0, index=prices.index)
        feats["oil_mom20"] = 0.0
        feats["oil_mom60"] = 0.0
        feats["oil_rv20"] = 0.0

    # Gold features (real-rate / stagflation / flight-to-safety regime)
    # gold price and the momentum
    if "gold" in macro and macro["gold"].notna().any():
        gold = macro["gold"].where(macro["gold"] > 0).ffill().bfill()
        gold_lr = np.log(gold / gold.shift(1))
        gold_mom20 = gold_lr.rolling(20, min_periods=15).sum()
        mkt_mom20 = log_rets[BENCHMARK_ASSET].rolling(20, min_periods=15).sum()
        gold_qqq_raw = gold_mom20 - mkt_mom20
        feats["gold_mom20"] = gold_mom20.clip(-0.2, 0.2) * 5
        feats["gold_mom60"] = gold_lr.rolling(60, min_periods=40).sum().clip(-0.4, 0.4) * 2.5
        feats["gold_qqq_20"] = gold_qqq_raw.clip(-0.3, 0.3) * 3
    else:
        gold_qqq_raw = pd.Series(0.0, index=prices.index)
        feats["gold_mom20"] = 0.0
        feats["gold_mom60"] = 0.0
        feats["gold_qqq_20"] = 0.0

    # ---- Vol-timing features: S&P 500 macro IV (^VIX) vs S&P 500 macro RV (SPY 20d RV) ----
    if "spy" in macro and macro["spy"].notna().any():
        spy = macro["spy"].where(macro["spy"] > 0).ffill().bfill()
    else:
        spy = prices[BENCHMARK_ASSET]
    spy_lr = np.log(spy / spy.shift(1))
    spy_rv20 = spy_lr.rolling(20, min_periods=15).std() * np.sqrt(252) * 100
    feats["spy_rv20"] = spy_rv20.clip(5, 80) / 100
    iv_rv = vix - spy_rv20  # S&P 500 IV minus S&P 500 20d RV (vol points, matched S&P 500 macro underlying)
    feats["iv_rv"] = iv_rv.clip(-20, 30) / 20
    feats["iv_rv_pct"] = iv_rv.rolling(252, min_periods=20).rank(pct=True).fillna(0.5)
    if "vix3m" in macro and macro["vix3m"].notna().any():
        term_slope = macro["vix3m"] - vix  # < 0 = backwardation (front bid)
    else:
        term_slope = pd.Series(0.0, index=prices.index)
    feats["term_slope"] = term_slope.clip(-10, 10) / 5
    vix_chg5 = vix - vix.shift(5)
    feats["vix_chg5"] = vix_chg5.clip(-10, 10) / 5
    spy_low5 = spy.rolling(5, min_periods=3).min()
    turn_s = ((vix_chg5 < -1.0) & (spy >= spy_low5)).astype(float)
    feats["turn"] = turn_s
    if "vvix" in macro and macro["vvix"].notna().any():
        feats["vvix"] = macro["vvix"].clip(50, 200) / 100
    else:
        feats["vvix"] = 0.0

    # ---- Strategy weights + trailing strategy returns ----
    macro_small = pd.DataFrame({
        "vix": vix, "curve": curve, "iv_rv": iv_rv,
        "term_slope": term_slope, "vix_chg5": vix_chg5, "turn": turn_s,
        "tnx_chg20": tnx_chg20_raw, "oil_mom20": oil_mom20_raw,
        "hyg_ief_20": hyg_ief_raw, "gold_qqq_20": gold_qqq_raw,
    })
    strat_w = compute_strategy_weights(prices, macro_small)
    strat_tr = strategy_trailing_returns(strat_w, log_rets.to_numpy(),
                                         window=TRAILING_WINDOW)
    for k, s in enumerate(STRATEGIES):
        feats[f"strat_{s}"] = pd.Series(strat_tr[:, k], index=prices.index).clip(-0.05, 0.05) * 20

    df = pd.DataFrame({**feats, **rets})
    mask = (~df.isna().any(axis=1)) & (df.index >= pd.Timestamp(start_date))
    df = df[mask]
    strat_w = strat_w[mask.to_numpy()]
    df.index.name = "date"
    feature_cols = list(feats.keys())
    ret_cols = list(rets.keys())
    return df, feature_cols, ret_cols, strat_w

# ================= 4. Synthetic data (offline pipeline check only, not using actual data) =================
def make_synthetic(n_days: int | None = None, seed: int = 7):
    """Synthetic data: regime-switching GBM + synthetic macro. Offline
    pipeline check only (dynamically spans WARMUP_START through late 2026)."""
    rng = np.random.default_rng(seed)
    if n_days is None:
        dates = pd.bdate_range(WARMUP_START, "2026-12-16")
        n_days = len(dates)
    else:
        dates = pd.date_range(WARMUP_START, periods=n_days, freq="B")
    regime = np.repeat(rng.integers(0, 3, n_days // 60 + 1), 60)[:n_days]
    vols = np.array([0.008, 0.025, 0.012])
    drifts = np.array([0.0008, -0.0012, 0.0002])
    closes, volumes = {}, {}
    for i, a in enumerate(ASSETS):
        v = vols[regime] * (0.6 + 0.18 * i) if a != "SGOV" else np.full(n_days, 0.0004)
        d = drifts[regime] if a != "SGOV" else np.full(n_days, 0.00008)
        lr = d + v * rng.standard_normal(n_days)
        closes[a] = pd.Series(100 * np.exp(np.cumsum(lr)), index=dates)
        volumes[a] = pd.Series(np.exp(rng.normal(10, 0.5, n_days)), index=dates)
    vix = pd.Series(np.where(regime == 1, 32, np.where(regime == 0, 14, 20))
                    + rng.normal(0, 2, n_days), index=dates).clip(10, 60)
    curve = pd.Series(np.where(regime == 1, -0.5, 1.0) + rng.normal(0, 0.15, n_days), index=dates)
    vix3m = pd.Series(vix.values + np.where(regime == 1, -3.0, 2.0)
                      + rng.normal(0, 0.5, n_days), index=dates)
    vvix = pd.Series(np.where(regime == 1, 130, 90) + rng.normal(0, 5, n_days),
                     index=dates).clip(60, 200)
    oil = pd.Series(70 * np.exp(np.cumsum(rng.normal(0.0001, 0.02, n_days))), index=dates)
    gold = pd.Series(
        180 * np.exp(np.cumsum(np.where(regime == 1, 0.0008, 0.0002) + 0.009 * rng.standard_normal(n_days))),
        index=dates,
    )
    spy_syn = pd.Series(
        100 * np.exp(np.cumsum(drifts[regime] + vols[regime] * 0.8 * rng.standard_normal(n_days))),
        index=dates,
    )
    macro = pd.DataFrame({
        "vix": vix, "spy": spy_syn,
        "tnx": pd.Series(4.0 + rng.normal(0, 0.3, n_days), index=dates),
        "dgs10": pd.Series(4.0 + rng.normal(0, 0.3, n_days), index=dates),
        "dgs2": pd.Series(3.5 + rng.normal(0, 0.3, n_days), index=dates),
        "hy": pd.Series(4.0 + rng.normal(0, 0.5, n_days), index=dates),
        "dxy": pd.Series(100 + np.cumsum(rng.normal(0, 0.2, n_days)), index=dates),
        "hyg": pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.005, n_days))), index=dates),
        "ief": pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.003, n_days))), index=dates),
        "fvx": pd.Series(3.8 + rng.normal(0, 0.3, n_days), index=dates),
        "oil": oil, "gold": gold,
        "vix3m": vix3m, "vvix": vvix,
    })
    return build_from_prices(pd.DataFrame(closes), pd.DataFrame(volumes), macro)


def build_dataset(refresh: bool = False, synthetic: bool = False):
    cache = DATA_DIR / "dataset.csv"
    wcache = DATA_DIR / "strat_weights.npy"
    if synthetic:
        print("[data] synthetic-data mode (offline test only)")
        return make_synthetic()
    if cache.exists() and wcache.exists() and not refresh:
        df = pd.read_csv(cache, parse_dates=["date"], index_col="date")
        sw = np.load(wcache)
        ret_cols = [f"{a}_ret" for a in ASSETS]
        cached_rets = [c for c in df.columns if c.endswith("_ret")]
        expected_strats = [f"strat_{s}" for s in STRATEGIES]
        cached_strats = [c for c in df.columns if c.startswith("strat_")]
        cache_ok = (
            cached_rets == ret_cols
            and cached_strats == expected_strats
            and sw.shape == (len(df), len(STRATEGIES), len(ASSETS))
            and "oil_mom20" in df.columns
            and "gold_mom20" in df.columns
            and "spy_rv20" in df.columns
            and "vxn" not in df.columns
            and f"{ASSETS[CASH_IDX]}_rsi" not in df.columns
            and len(df) > 0
            and df.index[0] <= pd.Timestamp(START_DATE) + pd.Timedelta(days=15)
        )
        if cache_ok:
            print(f"[data] reading cache {cache}")
            feature_cols = [c for c in df.columns if c not in ret_cols]
            return df, feature_cols, ret_cols, sw
        print("[data] cache does not match current universe/dates; rebuilding...")
    prices, volumes = fetch_prices()
    macro = fetch_macro(prices.index)
    df, feature_cols, ret_cols, strat_w = build_from_prices(prices, volumes, macro)
    df.to_csv(cache)
    np.save(wcache, strat_w)
    print(f"[data] dataset cached: {df.shape}, {df.index[0].date()} ~ {df.index[-1].date()}")
    return df, feature_cols, ret_cols, strat_w


def train_test_split(df: pd.DataFrame, strat_w: np.ndarray):
    train_mask = np.asarray(
        (df.index >= pd.Timestamp(START_DATE)) & (df.index <= pd.Timestamp(TRAIN_END))
    )
    test_mask = np.asarray(df.index >= pd.Timestamp(TEST_START))
    return (df[train_mask], strat_w[train_mask]), (df[test_mask], strat_w[test_mask])
