#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Yahoo-only Equity Options Portfolio Backtester
(Conviction Sizing + Recency Weighting, ATM Calls/Puts, Black–Scholes pricing)

Upgrades vs previous version:
- Much richer time-series features for the Random Forest:
    • Lag windows of returns, volatility, RSI, and z-scored price
    • Rolling trend/slope, skew, kurtosis
    • Multi-horizon past returns (5/10/20 days)
- Basic cross-sectional features:
    • Cross-sectional median-relative return and vol per date
    • Cross-sectional percentile ranks of past 20d return and AnnVol

Trading logic is unchanged:
- Rolling train/hold windows.
- RF with recency-weighted samples + optional calibration.
- Top-N selection by conviction |p_up - p_down|.
- Convert conviction into exposure, then into option premium budgets.
- Buy ATM calls/puts with Black–Scholes, hold for HOLD_WIN bars.
"""

import warnings, numpy as np, pandas as pd
from datetime import datetime
import yfinance as yf
from tqdm import tqdm
from math import log, sqrt, exp, erf

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")
np.random.seed(42)

# ───────────────────────── SETTINGS ─────────────────────────
START, END        = "2022-01-01", datetime.today().strftime("%Y-%m-%d")
TRAIN_WIN         = 200
HOLD_WIN          = 20                # also the option holding window (T)
INIT_NAV          = 10_000.0

UP_TARGET         = 0.05
DOWN_TARGET       = -0.05

# Recency weighting
USE_TIME_DECAY            = True
DECAY_HALF_LIFE_STEPS     = 120

# Exposure controls (unchanged logic)
MAX_ABS_EXPOSURE          = 0.90
TARGET_ANN_VOL_PER_TRADE  = 0.35
NEUTRAL_GAP               = 0.10
MAX_ABS_EXPOSURE_CHANGE   = 0.15
VOL_GOV_CEIL              = 1.20

# Option sizing (premium budgets instead of notional)
# Base premium budget: capital_per * PREMIUM_BUDGET_FRAC; scaled by |exposure|
PREMIUM_BUDGET_FRAC       = 0.25      # ~25% of capital_per as base premium budget
MAX_PREMIUM_PER_TRADE     = 0.10      # ≤10% of NAV in premium per name
PORTFOLIO_PREMIUM_CAP     = 0.40      # ≤40% of NAV total premium deployed

# Option pricing
RISK_FREE_RATE            = 0.00      # daily rates negligible; set to 0
DIV_YIELD                 = 0.00      # ignore dividends for simplicity
STICKY_VOL                = True      # use entry IV at exit; if False, recompute from HV at exit
OPTION_MULTIPLIER         = 100       # US equity options

# Prob/return clamps
CLIP_PROB = (0.02, 0.98)

# Fees: bps on option premium (both entry and exit)
OPTION_FEE_BPS = 20.0                 # 0.20% per side of premium

# Backtest knobs
TOP_N_TRADE   = 6
VERBOSE       = True
LOG_BUDGETS   = True

# Annualization
ANNUAL_BARS  = 252
VOL_LOOKBACK = 30

# Calibration split inside train window
CALIB_FRAC = 0.2

# Time-series feature knobs
TS_N_LAGS = 20   # number of lagged values to create for key series

# ───────────────────────── UNIVERSE ─────────────────────────
def get_stock_universe():
    # 10 highly traded, volatile US equities (good options liquidity)
    return ["PG", "KO", "PEP", "JNJ", "MRK", "WMT", "HD", "MCD", "COST", "IBM"]

TICKERS = get_stock_universe()

# ───────────────────────── HELPERS ─────────────────────────
def compute_rsi(series: pd.Series, n: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = -delta.clip(upper=0).rolling(n).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)

def add_lagged_window_features(df: pd.DataFrame, column: str, n_lags: int) -> pd.DataFrame:
    """Create column_lag1 ... column_lagN using past values of df[column]."""
    for i in range(1, n_lags + 1):
        df[f"{column}_lag{i}"] = df[column].shift(i)
    return df

def rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """
    Rolling linear regression slope of `series` on time index (0..window-1).
    Approximates trend strength.
    """
    x = np.arange(window, dtype=float)

    def _slope(y: np.ndarray) -> float:
        if np.any(np.isnan(y)):
            return np.nan
        x_mean = x.mean()
        y_mean = y.mean()
        denom = np.sum((x - x_mean) ** 2)
        if denom == 0:
            return 0.0
        return float(np.sum((x - x_mean) * (y - y_mean)) / denom)

    return series.rolling(window).apply(_slope, raw=True)

def compute_features(price: pd.Series) -> pd.DataFrame:
    """Richer time-series feature set for a single ticker."""
    price = price.astype("float64")
    ret = price.pct_change()

    df = pd.DataFrame(index=price.index)

    # Basic 1-day lag return
    df["Return1"] = ret.shift(1)

    # Moving averages (levels)
    ma5  = price.rolling(5).mean()
    ma20 = price.rolling(20).mean()
    df["MA5"]  = ma5.shift(1)
    df["MA20"] = ma20.shift(1)

    # Deviation from MA5 (raw)
    df["MA5_Dev"] = (price - ma5).shift(1)

    # Short-term volatility
    df["Vol5"] = ret.rolling(5).std().shift(1)

    # RSI
    df["RSI14"] = compute_rsi(price).shift(1)

    # MACD
    ema12 = price.ewm(span=12).mean()
    ema26 = price.ewm(span=26).mean()
    df["MACD"] = (ema12 - ema26).shift(1)

    # Simple lags of returns (already present, but keep)
    df["Lag1"] = ret.shift(1)
    df["Lag2"] = ret.shift(2)
    df["Lag3"] = ret.shift(3)

    # Normalize some indicators by previous close
    denom = price.shift(1).replace(0, np.nan)
    for c in ["MA5", "MA20", "MA5_Dev", "MACD"]:
        df[c] = df[c] / denom

    # Multi-horizon past returns (backward-looking)
    df["PastRet5"]  = price.pct_change(5).shift(1)
    df["PastRet10"] = price.pct_change(10).shift(1)
    df["PastRet20"] = price.pct_change(20).shift(1)

    # Annualized volatility from VOL_LOOKBACK
    df["AnnVol"] = ret.rolling(VOL_LOOKBACK).std().shift(1) * np.sqrt(ANNUAL_BARS)

    # Moving-average "premium" metrics
    df["MA20_raw"]   = ma20
    df["MA_premium"] = (price / df["MA20_raw"] - 1.0)

    # Z-scored price (20-day window)
    roll_mean_20 = price.rolling(20).mean()
    roll_std_20  = price.rolling(20).std()
    df["ZPrice"] = ((price - roll_mean_20) / roll_std_20).shift(1)

    # Rolling trend / slope features (price level)
    df["Trend20"] = rolling_slope(price, 20).shift(1)
    df["Trend50"] = rolling_slope(price, 50).shift(1)

    # Rolling skew / kurt of returns
    df["RetSkew20"] = ret.rolling(20).skew().shift(1)
    df["RetKurt20"] = ret.rolling(20).kurt().shift(1)

    # Time-series lag windows for key series
    df = add_lagged_window_features(df, "Return1", TS_N_LAGS)
    df = add_lagged_window_features(df, "Vol5",    TS_N_LAGS)
    df = add_lagged_window_features(df, "RSI14",   TS_N_LAGS)
    df = add_lagged_window_features(df, "ZPrice",  TS_N_LAGS)

    # Store close separately (for labels & options)
    df["Close"] = price

    return df

def max_drawdown(series: pd.Series) -> float:
    roll_max = series.cummax()
    return (series / roll_max - 1.0).min()

def ann_sharpe(step_returns: pd.Series, steps_per_year: float) -> float:
    r = step_returns.dropna()
    if r.empty:
        return np.nan
    mu, sd = r.mean(), r.std(ddof=0)
    return (mu * steps_per_year) / (sd * np.sqrt(steps_per_year)) if sd > 0 else np.nan

def ann_sortino(step_returns: pd.Series, steps_per_year: float) -> float:
    r = step_returns.dropna()
    if r.empty:
        return np.nan
    downside = r[r < 0]
    dd = downside.std(ddof=0)
    mu = r.mean()
    return (mu * steps_per_year) / (dd * np.sqrt(steps_per_year)) if dd and dd > 0 else np.nan

def make_rf():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=7,
        random_state=42,
        n_jobs=-1,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
    )

def calibrate_prefit(model, X_cal, y_cal, sample_weight=None, method="sigmoid"):
    if len(np.unique(y_cal)) < 2:
        return model
    cal = CalibratedClassifierCV(model, cv="prefit", method=method)
    try:
        cal.fit(X_cal, y_cal, sample_weight=sample_weight)
    except TypeError:
        cal.fit(X_cal, y_cal)
    return cal

# ---- Black–Scholes pricing helpers ----
def _phi(x):  # standard normal CDF
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))

def _bs_price(S, K, T, sigma, r=0.0, q=0.0, is_call=True):
    # Guardrails
    S = float(max(S, 1e-12))
    K = float(max(K, 1e-12))
    T = float(max(T, 1e-6))
    sigma = float(max(sigma, 1e-6))
    r = float(r)
    q = float(q)
    d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    df_r = exp(-r * T)
    df_q = exp(-q * T)
    if is_call:
        return df_q * S * _phi(d1) - df_r * K * _phi(d2)
    else:
        return df_r * K * _phi(-d2) - df_q * S * _phi(-d1)

def _ann_sigma_from_series(price: pd.Series, lookback: int) -> float:
    ret = price.pct_change()
    return float(ret.rolling(lookback).std().iloc[-1] * np.sqrt(ANNUAL_BARS))

def add_cross_sectional_features(feat_by_tkr: dict) -> dict:
    """
    Add simple cross-sectional features per date:
    - XS_median_ret, XS_median_vol (universe medians)
    - XS_ret_rel, XS_vol_rel (ticker value minus median)
    - XS_ret20_rank, XS_vol_rank (percentile ranks)
    """
    frames = []
    for tkr, df in feat_by_tkr.items():
        tmp = df.copy()
        tmp["Ticker"] = tkr
        tmp = tmp.reset_index().rename(columns={"index": "Date"})
        frames.append(tmp)

    big = pd.concat(frames, ignore_index=True)

    # Group by date for cross-sectional stats
    grp = big.groupby("Date", group_keys=False)

    big["XS_median_ret"] = grp["Return1"].transform("median")
    big["XS_median_vol"] = grp["AnnVol"].transform("median")

    big["XS_ret_rel"] = big["Return1"] - big["XS_median_ret"]
    big["XS_vol_rel"] = big["AnnVol"] - big["XS_median_vol"]

    # Use PastRet20 and AnnVol for cross-sectional percentile ranks
    def rank_pct(x: pd.Series) -> pd.Series:
        return x.rank(method="average", pct=True)

    big["XS_ret20_rank"] = grp["PastRet20"].transform(rank_pct)
    big["XS_vol_rank"]   = grp["AnnVol"].transform(rank_pct)

    # Split back by ticker
    new_feat_by_tkr = {}
    for tkr, df_t in big.groupby("Ticker"):
        df_local = df_t.drop(columns=["Ticker"]).set_index("Date").sort_index()
        new_feat_by_tkr[tkr] = df_local

    return new_feat_by_tkr

# ─────────────────────── DATA PREPARATION ───────────────────
print(f"Downloading data for {len(TICKERS)} tickers (Yahoo OHLC)…")
raw = yf.download(TICKERS, start=START, end=END, progress=False, group_by="ticker", auto_adjust=False)
if raw.empty:
    raise RuntimeError("No data downloaded.")

feat_by_tkr, ohlc_by_tkr = {}, {}
for t in TICKERS:
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw[t]["Close"].dropna()
            high  = raw[t]["High"].reindex(close.index).astype("float64")
            low   = raw[t]["Low"].reindex(close.index).astype("float64")
            open_ = raw[t]["Open"].reindex(close.index).astype("float64")
        else:
            # single ticker case, but here we always pass list → MultiIndex
            close = raw["Close"].dropna()
            high  = raw["High"].reindex(close.index).astype("float64")
            low   = raw["Low"].reindex(close.index).astype("float64")
            open_ = raw["Open"].reindex(close.index).astype("float64")

        if close.empty:
            continue

        df = compute_features(close)

        # Label: forward HOLD_WIN return
        df["FwdRet"] = df["Close"].shift(-HOLD_WIN) / df["Close"] - 1.0

        tgt = pd.Series(1, index=df.index)
        tgt[df["FwdRet"] > UP_TARGET] = 2
        tgt[df["FwdRet"] < DOWN_TARGET] = 0
        df["Target3"] = tgt

        # Drop rows with NaNs across any feature/label
        df = df.dropna()

        ohlc = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close}).reindex(df.index).dropna()

        if len(df) >= TRAIN_WIN + HOLD_WIN + 1 and not ohlc.empty:
            feat_by_tkr[t] = df
            ohlc_by_tkr[t] = ohlc
    except Exception:
        continue

if not feat_by_tkr:
    raise RuntimeError("No symbol had enough history after feature prep.")

# Cross-sectional feature augmentation (on existing per-ticker DFS)
feat_by_tkr = add_cross_sectional_features(feat_by_tkr)

# init exposure memory AFTER we know what's tradable
prev_exposures = {t: 0.0 for t in feat_by_tkr.keys()}

# Union calendar
master_dates = set()
for df in feat_by_tkr.values():
    master_dates |= set(df.index)
dates = sorted(master_dates)
if len(dates) < TRAIN_WIN + HOLD_WIN + 1:
    raise RuntimeError("Not enough dates after union calendar build.")

# ─────────────────────── PORTFOLIO BACKTEST ─────────────────
portfolio_nav = INIT_NAV
nav_series, step_ret_series = [], []
feature_cols = None

steps = range(0, len(dates) - TRAIN_WIN - HOLD_WIN, HOLD_WIN)
print(f"Stepping {len(list(steps))} windows on union calendar…")

per_asset = {
    k: {"wins": 0, "trades": 0, "long_wins": 0, "long_trades": 0, "short_wins": 0, "short_trades": 0}
    for k in feat_by_tkr.keys()
}
time_in_market_steps, total_steps = 0, 0

fee_rate_opt = OPTION_FEE_BPS / 10_000.0
last_actions_rows, last_te, last_notes = [], None, {}

for s in tqdm(steps, desc="Portfolio"):
    tr_start, tr_end = s, s + TRAIN_WIN
    ts_start, ts_end = tr_end, tr_end + HOLD_WIN
    t0, te = dates[ts_start], dates[ts_end - 1]
    total_steps += 1

    # 1) Score per asset
    scored = []
    for tkr, df in feat_by_tkr.items():
        try:
            tr_slice = df.loc[dates[tr_start]:dates[tr_end - 1]]
            ts_slice = df.loc[dates[ts_start]:dates[ts_end - 1]]
            ohlc_ts  = ohlc_by_tkr[tkr].loc[dates[ts_start]:dates[ts_end - 1]]
        except Exception:
            continue
        if len(tr_slice) != TRAIN_WIN or len(ts_slice) != HOLD_WIN or len(ohlc_ts) != HOLD_WIN:
            continue

        if feature_cols is None:
            feature_cols = [
                c
                for c in tr_slice.columns
                if c not in ("Target", "Target3", "Close", "FwdRet", "AnnVol", "MA20_raw", "MA_premium")
            ]

        # Recency weights
        idx = np.arange(len(tr_slice), dtype=float)
        if USE_TIME_DECAY:
            hl = max(1.0, float(DECAY_HALF_LIFE_STEPS))
            lam = np.log(2.0) / hl
            w_all = np.exp(lam * (idx - idx.max()))
        else:
            w_all = np.ones(len(tr_slice), dtype=float)

        X_all = tr_slice[feature_cols].values
        y_all = tr_slice["Target3"].values.astype(int)

        split_idx = max(10, int((1.0 - CALIB_FRAC) * len(tr_slice)))
        X_fit, y_fit = X_all[:split_idx], y_all[:split_idx]
        X_cal, y_cal = X_all[split_idx:], y_all[split_idx:]
        w_fit, w_cal = w_all[:split_idx], w_all[split_idx:]

        if np.unique(y_fit).size < 2:
            p_up, p_down = 1.0 / 3.0, 1.0 / 3.0
        else:
            base = make_rf()
            try:
                base.fit(X_fit, y_fit, sample_weight=w_fit)
            except TypeError:
                base.fit(X_fit, y_fit)

            model = (
                calibrate_prefit(base, X_cal, y_cal, sample_weight=w_cal, method="sigmoid")
                if len(X_cal) >= 20 and np.unique(y_cal).size >= 2
                else base
            )

            proba = model.predict_proba(ts_slice[feature_cols].iloc[0:1])[0]
            cls = getattr(model, "classes_", None)
            prob_map = {int(c): float(p) for c, p in zip(cls, proba)} if cls is not None else {}
            eps = 1e-6
            p_down = np.clip(prob_map.get(0, eps), *CLIP_PROB)
            p_up = np.clip(prob_map.get(2, eps), *CLIP_PROB)

        scored.append((tkr, float(p_up), float(p_down), ts_slice, ohlc_ts))

    if not scored:
        continue

    # 2) Top-N by conviction
    k = min(TOP_N_TRADE, len(scored))
    top = sorted(scored, key=lambda x: abs(x[1] - x[2]), reverse=True)[:k]

    # 3) Vol-targeted, conviction-aware sizing -> exposure ∈ [-MAX,+MAX]
    exposures = []
    for tkr, p_up, p_down, ts_slice, ohlc_ts in top:
        ann_vol = float(ts_slice["AnnVol"].iloc[0]) if "AnnVol" in ts_slice.columns else np.nan
        raw_dir = p_up - p_down

        if abs(raw_dir) < NEUTRAL_GAP:
            direction, strength = 0, 0.0
        else:
            direction = int(np.sign(raw_dir))
            strength = min(1.0, abs(raw_dir) / 0.5)

        if np.isnan(ann_vol) or ann_vol <= 1e-8 or direction == 0:
            net_exp = 0.0
        else:
            vol_den = ann_vol
            if ann_vol > VOL_GOV_CEIL:
                vol_den = ann_vol * (ann_vol / VOL_GOV_CEIL)
            risk_scale = TARGET_ANN_VOL_PER_TRADE / vol_den
            strength_boost = 0.5 + 0.5 * strength
            raw = direction * risk_scale * strength_boost
            net_exp = float(np.clip(raw, -MAX_ABS_EXPOSURE, MAX_ABS_EXPOSURE))

        prev = prev_exposures.get(tkr, 0.0)
        delta = np.clip(net_exp - prev, -MAX_ABS_EXPOSURE_CHANGE, MAX_ABS_EXPOSURE_CHANGE)
        net_exp = prev + delta

        exposures.append((tkr, p_up, p_down, ts_slice, ohlc_ts, net_exp))

    # 4) Premium budget caps (per-trade & portfolio)
    active_count = max(1, sum(1 for *_x, ne in exposures if abs(ne) > 0))
    capital_per = portfolio_nav / active_count
    premium_base = capital_per * PREMIUM_BUDGET_FRAC

    clamped = []
    premium_sum = 0.0
    for (tkr, pu, pdn, ts, ohlc, ne) in exposures:
        # intended premium spend scales with |exposure|
        intended_prem = premium_base * abs(ne)
        per_trade_cap = MAX_PREMIUM_PER_TRADE * portfolio_nav
        prem = min(intended_prem, per_trade_cap)
        clamped.append((tkr, pu, pdn, ts, ohlc, ne, prem))
        premium_sum += prem

    cap_prem = PORTFOLIO_PREMIUM_CAP * portfolio_nav
    if premium_sum > cap_prem and premium_sum > 0:
        scale = cap_prem / premium_sum
        exposures2 = []
        for (tkr, pu, pdn, ts, ohlc, ne, prem) in clamped:
            exposures2.append((tkr, pu, pdn, ts, ohlc, ne, prem * scale))
        exposures = exposures2
        premium_sum = cap_prem
    else:
        exposures = clamped

    # remember final exposures for next step
    for (tkr, *_rest, ne, _prem) in exposures:
        prev_exposures[tkr] = ne

    if LOG_BUDGETS and VERBOSE:
        print(
            f"  Premium deployed/NAV: {premium_sum/portfolio_nav:.2f}×  "
            f"(per-trade cap={MAX_PREMIUM_PER_TRADE:.2f}× NAV, portfolio cap={PORTFOLIO_PREMIUM_CAP:.2f}× NAV)"
        )

    # 5) Option PnL (Black–Scholes entry/exit)
    step_pnl_sum = 0.0
    nonzero_exps = 0

    todays_map = {
        tkr: {"Action": "Flat", "ExposureFrac": 0.0, "PremiumUSD": 0.0, "Entry": np.nan, "Strike": np.nan}
        for (tkr, *_rest) in scored
    }

    for tkr, p_up, p_down, ts_slice, ohlc_ts, net_exp, prem_budget in exposures:
        pos_dir = int(np.sign(net_exp))
        if pos_dir == 0 or prem_budget <= 0:
            S0_tmp = float(ohlc_ts["Open"].iloc[0])
            todays_map[tkr] = {
                "Action": "Flat",
                "ExposureFrac": 0.0,
                "PremiumUSD": 0.0,
                "Entry": S0_tmp,
                "Strike": np.nan,
            }
            continue
        nonzero_exps += 1

        S0 = float(ohlc_ts["Open"].iloc[0])
        Se = float(ohlc_ts["Close"].iloc[-1])

        # time to expiry in years (approx: HOLD_WIN trading days)
        T = HOLD_WIN / ANNUAL_BARS

        # IV estimate from rolling HV at start
        sigma0 = float(ts_slice["AnnVol"].iloc[0])
        sigma0 = max(sigma0, 1e-6)

        # ATM strike
        K = S0

        is_call = pos_dir > 0
        price_entry = _bs_price(S0, K, T, sigma0, r=RISK_FREE_RATE, q=DIV_YIELD, is_call=is_call)

        # contracts to match premium budget
        contracts = prem_budget / max(price_entry * OPTION_MULTIPLIER, 1e-12)
        contracts = float(np.floor(contracts * 1000) / 1000.0)  # granularity (optional)

        # If entry price is effectively zero or no contracts, skip
        if contracts <= 0 or price_entry <= 0:
            todays_map[tkr] = {
                "Action": "Flat",
                "ExposureFrac": 0.0,
                "PremiumUSD": 0.0,
                "Entry": S0,
                "Strike": K,
            }
            continue

        # Exit pricing
        if STICKY_VOL:
            sigma_exit = sigma0
        else:
            sigma_exit = float(ts_slice["AnnVol"].iloc[-1])
            sigma_exit = max(sigma_exit, 1e-6)

        price_exit = _bs_price(
            Se, K, T=1e-6, sigma=sigma_exit, r=RISK_FREE_RATE, q=DIV_YIELD, is_call=is_call
        )  # tiny T at exit

        # Fees on premium (entry + exit)
        fees = (price_entry + price_exit) * OPTION_MULTIPLIER * contracts * fee_rate_opt

        pnl = (price_exit - price_entry) * OPTION_MULTIPLIER * contracts - fees
        step_pnl_sum += pnl

        todays_map[tkr] = {
            "Action": ("Call" if is_call else "Put"),
            "ExposureFrac": float(net_exp),
            "PremiumUSD": float(price_entry * OPTION_MULTIPLIER * contracts),
            "Entry": float(S0),
            "Strike": float(K),
        }

        # tracking stats
        d = per_asset[tkr]
        d["trades"] += 1
        if is_call:
            d["long_trades"] += 1
        else:
            d["short_trades"] += 1
        if pnl > 0:
            d["wins"] += 1
            if is_call:
                d["long_wins"] += 1
            else:
                d["short_wins"] += 1

    time_in_market_steps += 1 if nonzero_exps > 0 else 0

    old_nav = portfolio_nav
    portfolio_nav = max(0.01 * INIT_NAV, portfolio_nav + step_pnl_sum)
    nav_series.append((te, portfolio_nav))
    step_ret_series.append((te, (portfolio_nav - old_nav) / max(old_nav, 1e-12)))

    if VERBOSE:
        prem_turnover = premium_sum / max(portfolio_nav, 1e-12)
        print(
            f"[{te.date()}] NAV=${portfolio_nav:,.2f}  StepPnL={step_pnl_sum:+.2f}  Traded={nonzero_exps}  "
            f"Premium≈{prem_turnover:.2f}× NAV"
        )

    last_actions_rows = []
    for tkr in sorted(todays_map.keys()):
        r = todays_map[tkr]
        last_actions_rows.append(
            (tkr, r["Action"], r["ExposureFrac"], r["PremiumUSD"], r["Entry"], r["Strike"])
        )
    last_te = te
    last_notes = {
        "PortfolioNAV": portfolio_nav,
        "PremiumToNAV": (premium_sum / max(portfolio_nav, 1e-12)),
        "PerTradePremiumCap": MAX_PREMIUM_PER_TRADE,
        "PortfolioPremiumCap": PORTFOLIO_PREMIUM_CAP,
        "StickyVol": STICKY_VOL,
    }

# ───────────────────────── RESULTS ─────────────────────────
nav_df = pd.DataFrame(nav_series, columns=["Date", "NAV"]).set_index("Date").sort_index()
ret_df = pd.DataFrame(step_ret_series, columns=["Date", "StepRet"]).set_index("Date").sort_index()

if nav_df.empty:
    print("No portfolio NAV produced. Check data coverage and window sizes.")
else:
    final_nav = float(nav_df["NAV"].iloc[-1])
    mdd = max_drawdown(nav_df["NAV"])
    years = (nav_df.index[-1] - nav_df.index[0]).days / 365.25
    cagr = (final_nav / INIT_NAV) ** (1 / years) - 1 if years > 0 else np.nan

    steps_per_year = ANNUAL_BARS / HOLD_WIN
    sharpe = ann_sharpe(ret_df["StepRet"], steps_per_year)
    sortino = ann_sortino(ret_df["StepRet"], steps_per_year)
    tim = time_in_market_steps / max(1, total_steps)

    print("\n=== PORTFOLIO RESULTS (Equity Options, ATM Calls/Puts, BS Pricing) ===")
    print(f"Universe size: {len(TICKERS)} | Top-N per step: {TOP_N_TRADE} | Steps: {len(nav_df):,}")
    print(f"FINAL NAV: ${final_nav:,.2f}  ({final_nav/INIT_NAV:.2f}×)")
    print(f"CAGR: {cagr:.2%} | Max Drawdown: {mdd:.1%} | Sharpe: {sharpe:.2f} | Sortino: {sortino:.2f}")
    print(f"Time in market (steps with premium deployed): {tim:.1%}")

    rows = []
    for tkr, d in per_asset.items():
        tr = d["trades"]
        lw = d["long_wins"]
        lt = d["long_trades"]
        sw = d["short_wins"]
        st = d["short_trades"]
        hr_all = (d["wins"] / tr) if tr > 0 else np.nan
        hr_long = (lw / lt) if lt > 0 else np.nan
        hr_short = (sw / st) if st > 0 else np.nan
        rows.append((tkr, tr, hr_all, lt, hr_long, st, hr_short))
    hit_df = (
        pd.DataFrame(
            rows,
            columns=[
                "Ticker",
                "Trades",
                "HitRate_All",
                "CallTrades",
                "HitRate_Call",
                "PutTrades",
                "HitRate_Put",
            ],
        )
        .sort_values("HitRate_All", ascending=False)
    )

    print("\nPer-asset hit rates:")
    if not hit_df.empty:
        fmt = {
            "HitRate_All": lambda x: f"{x:.2%}" if pd.notnull(x) else "NA",
            "HitRate_Call": lambda x: f"{x:.2%}" if pd.notnull(x) else "NA",
            "HitRate_Put": lambda x: f"{x:.2%}" if pd.notnull(x) else "NA",
        }
        print(hit_df.to_string(index=False, formatters=fmt))
    else:
        print("No trades.")

    print("\nSample NAV (every 5 steps):")
    print(nav_df.iloc[::5].head(10))

# ───────────────── TODAY'S ACTIONS (END-OF-SCRIPT PRINT) ─────────────────
if last_actions_rows:
    today_str = datetime.today().strftime("%Y-%m-%d")
    print(
        f"\n=== TODAY'S ACTIONS — {today_str} (window end: {last_te.date() if last_te is not None else 'N/A'}) ==="
    )
    actions_df = pd.DataFrame(
        last_actions_rows,
        columns=["Ticker", "Action", "ExposureFrac", "IntendedPremiumUSD", "EntryPrice", "Strike"],
    )
    actions_df["absExp"] = actions_df["ExposureFrac"].abs()
    actions_df = actions_df.sort_values(["absExp", "Ticker"], ascending=[False, True]).drop(
        columns=["absExp"]
    )

    print(
        f"Portfolio NAV: ${last_notes.get('PortfolioNAV', np.nan):,.2f} | "
        f"Premium / NAV: {last_notes.get('PremiumToNAV', np.nan):.2f}× | "
        f"Per-Trade Premium Cap: {last_notes.get('PerTradePremiumCap', np.nan):.2f}× NAV | "
        f"Portfolio Premium Cap: {last_notes.get('PortfolioPremiumCap', np.nan):.2f}× NAV | "
        f"StickyVol={last_notes.get('StickyVol', None)}"
    )

    with pd.option_context(
        "display.float_format",
        lambda v: f"{v:,.6f}" if isinstance(v, float) and abs(v) < 1000 else f"{v:,.2f}",
    ):
        print(actions_df.to_string(index=False))
else:
    print(
        "\n(No step windows executed; not enough data between START and END to form a train/hold cycle.)"
    )
