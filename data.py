"""Data layer: ETF prices (Yahoo, Nasdaq fallback) + macro (FRED CSV, Yahoo
fallback) -> feature engineering.

All free, no API key. Fetches are cached in data/cache/.
`--synthetic` mode runs the full pipeline offline (verifies the code, draws
no conclusions).

v3 changes vs v2:
- New vol-timing features: IV-RV spread (VIX minus SPY 20d realised vol),
  its 252d percentile, VIX term-structure slope (VIX3M - VIX), 5d VIX change,
  a VIX-turn flag (VIX fell > 1pt while SPY held its 5d low), and VVIX.
  VIX3M / VVIX are fetched best-effort; if Yahoo lacks them the features
  degrade to neutral values instead of breaking the build.
- Strategy trailing returns use the 10d window (was 20d).
"""
import time
import numpy as np
import pandas as pd
import requests

from config import (
    ASSETS,
    DATA_DIR,
    MACRO_TICKERS,
    START_DATE,
    STRATEGIES,
    TRAILING_WINDOW,
    TRAIN_END,
    VOL_TICKERS,
)
from strategies import compute_strategy_weights, strategy_trailing_returns

UA = {"User-Agent": "Mozilla/5.0 (semester project)"}
FRED_SERIES = ["DGS2", "DGS10", "T10Y2Y", "BAMLH0A0HYM2", "VIXCLS", "DTWEXBGS"]


def _get(url, params=None, timeout=25):
    r = requests.get(url, params=params, timeout=timeout, headers=UA)
    r.raise_for_status()
    return r


# ================= 1. ETF prices =================
def _yf_prices(tickers) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (closes, volumes), both DataFrames."""
    import yfinance as yf
    data = yf.download(tickers, start=START_DATE, auto_adjust=True,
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


def _nasdaq_price(sym: str) -> pd.Series:
    """Nasdaq official history endpoint, fallback: returns close prices
    (unadjusted, fallback only)."""
    url = f"https://api.nasdaq.com/api/quote/{sym}/historical"
    rows, frm = [], START_DATE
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


def fetch_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Yahoo first; on failure fall back to Nasdaq per ticker."""
    tickers = ASSETS + MACRO_TICKERS
    try:
        closes, vols = _yf_prices(tickers)
        have = [t for t in ASSETS if t in closes.columns and closes[t].notna().sum() > 200]
        if len(have) == len(ASSETS):
            print(f"[data] ETF prices <- Yahoo ({len(closes)} days)")
            return closes[ASSETS], vols[ASSETS]
        print(f"[data] Yahoo missing {set(ASSETS) - set(have)}, patching with Nasdaq")
    except Exception as e:  # noqa: BLE001
        print(f"[data] Yahoo failed ({str(e)[:60]}), switching to Nasdaq")
    closes, vols = {}, {}
    for sym in ASSETS:
        s = _nasdaq_price(sym)
        closes[sym] = s
        vols[sym] = pd.Series(np.nan, index=s.index)
        time.sleep(0.3)
    print("[data] ETF prices <- Nasdaq (fallback, unadjusted)")
    return pd.DataFrame(closes).sort_index(), pd.DataFrame(vols).sort_index()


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
    out["tnx"] = yh["^TNX"] if "^TNX" in yh else fred.get("DGS10")
    out["dgs2"] = fred.get("DGS2")
    out["dgs10"] = fred.get("DGS10")
    out["hy"] = fred.get("BAMLH0A0HYM2")
    out["dxy"] = yh["DX-Y.NYB"] if "DX-Y.NYB" in yh else fred.get("DTWEXBGS")
    out["hyg"] = yh["HYG"] if "HYG" in yh else None
    out["ief"] = yh["IEF"] if "IEF" in yh else None
    out["fvx"] = yh["^FVX"] if "^FVX" in yh else None
    # Best-effort vol-curve tickers; missing -> neutral features downstream.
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
                      macro: pd.DataFrame):
    """Assemble features + returns + strategy-weight matrix from raw
    prices/volumes/macro."""
    prices = prices.ffill()  # fill missing days with the last close, so one
    volumes = volumes.ffill()  # missing day cannot poison a rolling window
    log_rets = np.log(prices / prices.shift(1))
    feats, rets = {}, {}
    for a in ASSETS:
        c = prices[a]
        lr = log_rets[a]
        rets[f"{a}_ret"] = lr
        feats[f"{a}_rsi"] = rsi(c) / 100 - 0.5
        feats[f"{a}_macd"] = macd_hist(c).clip(-2, 2)
        feats[f"{a}_mom20"] = lr.rolling(20, min_periods=15).sum().clip(-0.5, 0.5)
        feats[f"{a}_mom60"] = lr.rolling(60, min_periods=40).sum().clip(-1, 1)
        feats[f"{a}_mom120"] = lr.rolling(120, min_periods=80).sum().clip(-1.5, 1.5)
        feats[f"{a}_rv20"] = lr.rolling(20, min_periods=15).std().clip(0, 0.1)
        feats[f"{a}_dist52"] = (c / c.rolling(252, min_periods=20).max() - 1).clip(-0.6, 0.2)
        feats[f"{a}_volz"] = zscore(np.log(volumes[a] + 1)).clip(-4, 4)

    # ---- Macro features ----
    vix = macro["vix"]
    feats["vix"] = vix.clip(5, 80) / 100
    feats["vix_pct"] = vix.rolling(252, min_periods=20).rank(pct=True).fillna(0.5)
    feats["tnx"] = macro["tnx"].clip(0, 8) / 10
    if macro["dgs10"].notna().any() and macro["dgs2"].notna().any():
        curve = macro["dgs10"] - macro["dgs2"]
    else:  # fall back to a 10Y-2Y proxy
        curve = macro["tnx"] - macro["fvx"]
    feats["curve"] = curve.clip(-2, 4) / 2
    feats["curve_chg20"] = (curve - curve.shift(20)).clip(-1, 1)
    feats["tnx_chg20"] = (macro["tnx"] - macro["tnx"].shift(20)).clip(-1.5, 1.5) / 2
    feats["hy_spread"] = macro["hy"].fillna(4.0).clip(2, 12) / 10
    feats["dxy_chg20"] = np.log(macro["dxy"] / macro["dxy"].shift(20)).clip(-0.1, 0.1) * 10
    if "hyg" in macro and "ief" in macro and macro["hyg"].notna().any() and macro["ief"].notna().any():
        feats["hyg_ief"] = (np.log(macro["hyg"] / macro["hyg"].shift(20))
                            - np.log(macro["ief"] / macro["ief"].shift(20))).clip(-0.2, 0.2) * 5
    else:
        feats["hyg_ief"] = 0.0

    # ---- Vol-timing features (v3): IV minus realised vol is the edge ----
    spy_rv20 = log_rets["SPY"].rolling(20, min_periods=15).std() * np.sqrt(252) * 100
    iv_rv = vix - spy_rv20  # vol points; > 0 means options are rich vs realised
    feats["iv_rv"] = iv_rv.clip(-20, 30) / 20
    feats["iv_rv_pct"] = iv_rv.rolling(252, min_periods=20).rank(pct=True).fillna(0.5)
    if "vix3m" in macro and macro["vix3m"].notna().any():
        term_slope = macro["vix3m"] - vix  # < 0 = backwardation (front bid)
    else:
        term_slope = pd.Series(0.0, index=prices.index)
    feats["term_slope"] = term_slope.clip(-10, 10) / 5
    vix_chg5 = vix - vix.shift(5)
    feats["vix_chg5"] = vix_chg5.clip(-10, 10) / 5
    spy_low5 = prices["SPY"].rolling(5, min_periods=3).min()
    feats["turn"] = ((vix_chg5 < -1.0) & (prices["SPY"] >= spy_low5)).astype(float)
    if "vvix" in macro and macro["vvix"].notna().any():
        feats["vvix"] = macro["vvix"].clip(50, 200) / 100
    else:
        feats["vvix"] = 0.0

    # ---- Strategy weights + trailing strategy returns ----
    macro_small = pd.DataFrame({
        "vix": vix, "curve": curve, "iv_rv": iv_rv,
        "term_slope": term_slope, "vix_chg5": vix_chg5,
    })
    strat_w = compute_strategy_weights(prices, macro_small)
    strat_tr = strategy_trailing_returns(strat_w, log_rets.to_numpy(),
                                         window=TRAILING_WINDOW)
    for k, s in enumerate(STRATEGIES):
        feats[f"strat_{s}"] = pd.Series(strat_tr[:, k], index=prices.index).clip(-0.05, 0.05) * 20

    df = pd.DataFrame({**feats, **rets})
    mask = ~df.isna().any(axis=1)
    df = df[mask]
    strat_w = strat_w[mask.to_numpy()]
    df.index.name = "date"
    feature_cols = list(feats.keys())
    ret_cols = list(rets.keys())
    return df, feature_cols, ret_cols, strat_w


def make_synthetic(n_days: int = 1500, seed: int = 7):
    """Synthetic data: regime-switching GBM + synthetic macro. Offline
    pipeline check only."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-10-20", periods=n_days, freq="B")
    regime = np.repeat(rng.integers(0, 3, n_days // 60 + 1), 60)[:n_days]
    vols = np.array([0.008, 0.025, 0.012])
    drifts = np.array([0.0008, -0.0012, 0.0002])
    closes, volumes = {}, {}
    for i, a in enumerate(ASSETS):
        v = vols[regime] * (0.6 + 0.25 * i) if a != "SGOV" else np.full(n_days, 0.0004)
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
    macro = pd.DataFrame({
        "vix": vix, "tnx": pd.Series(4.0 + rng.normal(0, 0.3, n_days), index=dates),
        "dgs10": pd.Series(4.0 + rng.normal(0, 0.3, n_days), index=dates),
        "dgs2": pd.Series(3.5 + rng.normal(0, 0.3, n_days), index=dates),
        "hy": pd.Series(4.0 + rng.normal(0, 0.5, n_days), index=dates),
        "dxy": pd.Series(100 + np.cumsum(rng.normal(0, 0.2, n_days)), index=dates),
        "hyg": pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.005, n_days))), index=dates),
        "ief": pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.003, n_days))), index=dates),
        "fvx": pd.Series(3.8 + rng.normal(0, 0.3, n_days), index=dates),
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
        print(f"[data] reading cache {cache}")
        df = pd.read_csv(cache, parse_dates=["date"], index_col="date")
        ret_cols = [f"{a}_ret" for a in ASSETS]
        feature_cols = [c for c in df.columns if c not in ret_cols]
        return df, feature_cols, ret_cols, np.load(wcache)
    prices, volumes = fetch_prices()
    macro = fetch_macro(prices.index)
    df, feature_cols, ret_cols, strat_w = build_from_prices(prices, volumes, macro)
    df.to_csv(cache)
    np.save(wcache, strat_w)
    print(f"[data] dataset cached: {df.shape}, {df.index[0].date()} ~ {df.index[-1].date()}")
    return df, feature_cols, ret_cols, strat_w


def train_test_split(df: pd.DataFrame, strat_w: np.ndarray):
    cut = pd.Timestamp(TRAIN_END)
    mask = np.asarray(df.index <= cut)
    return (df[mask], strat_w[mask]), (df[~mask], strat_w[~mask])
