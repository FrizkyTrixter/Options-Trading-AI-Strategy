#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Yahoo-only Call Option Portfolio Backtester vs Buy-and-Hold
===========================================================

This is the calls-only version of the original purged rolling strategy.

The model, labels, features, training window, calibration, cross-sectional
ranking, Top-N selection, exposure calculation, premium sizing, Black-Scholes
pricing, transaction fees and option exit rules are unchanged from the
original strategy comparison script.

The only option execution rule is:

    positive exposure -> buy an ATM call
    zero or negative exposure -> do not trade

The call-only strategy is compared against a fixed-share, equal-weight
buy-and-hold benchmark initialized at the same first trading-window open.

Bearish signals are ignored and are not replaced with other stocks. The model
is still the same three-class Random Forest and still estimates both upward
and downward probabilities because the original directional score is
probability_up - probability_down.

A purge gap of HOLD_WIN bars remains between training and trading, and a
runtime assertion verifies that the final training label resolves before the
out-of-sample test window starts.
"""

import warnings
from datetime import datetime
from math import erf, exp, log, sqrt

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm

warnings.filterwarnings("ignore")
np.random.seed(42)


# -----------------------------------------------------------------------------
# SETTINGS
# -----------------------------------------------------------------------------

START = "2022-01-01"
END = datetime.today().strftime("%Y-%m-%d")

TRAIN_WIN = 200
HOLD_WIN = 20
PURGE_WIN = HOLD_WIN

INIT_NAV = 10_000.0
BENCHMARK_ENTRY_FEE_BPS = 0.0

UP_TARGET = 0.05
DOWN_TARGET = -0.05

OPTION_EXIT_TARGET_PCT = 0.10
SELL_AT_TARGET = True

USE_TIME_DECAY = True
DECAY_HALF_LIFE_STEPS = 120

MAX_ABS_EXPOSURE = 0.90
TARGET_ANN_VOL_PER_TRADE = 0.35
NEUTRAL_GAP = 0.10
MAX_ABS_EXPOSURE_CHANGE = 0.15
VOL_GOV_CEIL = 1.20

PREMIUM_BUDGET_FRAC = 0.25
MAX_PREMIUM_PER_TRADE = 0.10
PORTFOLIO_PREMIUM_CAP = 0.40

RISK_FREE_RATE = 0.00
DIV_YIELD = 0.00
STICKY_VOL = True
OPTION_MULTIPLIER = 100
OPTION_FEE_BPS = 20.0

CLIP_PROB = (0.02, 0.98)
TOP_N_TRADE = 6

VERBOSE = True
LOG_BUDGETS = False

ANNUAL_BARS = 252
VOL_LOOKBACK = 30
CALIB_FRAC = 0.20
TS_N_LAGS = 20

STRATEGY_NAMES = ("CallsOnly",)


def get_stock_universe() -> list[str]:
    """Return the stock universe used by the strategy."""

    return [
        "PG",
        "KO",
        "PEP",
        "JNJ",
        "MRK",
        "WMT",
        "HD",
        "MCD",
        "COST",
        "IBM",
    ]


TICKERS = get_stock_universe()


# -----------------------------------------------------------------------------
# FEATURE HELPERS
# -----------------------------------------------------------------------------


def compute_rsi(series: pd.Series, n: int = 14) -> pd.Series:
    """Calculate a simple rolling RSI."""

    delta = series.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = -delta.clip(upper=0).rolling(n).mean()
    rs = gain / loss
    return 100.0 - 100.0 / (1.0 + rs)


def add_lagged_window_features(
    df: pd.DataFrame,
    column: str,
    n_lags: int,
) -> pd.DataFrame:
    """Add explicit lagged copies of one feature column."""

    for lag_number in range(1, n_lags + 1):
        df[f"{column}_lag{lag_number}"] = df[column].shift(lag_number)
    return df


def rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """Calculate a rolling ordinary-least-squares slope."""

    x = np.arange(window, dtype=float)

    def _slope(y: np.ndarray) -> float:
        if np.any(np.isnan(y)):
            return np.nan

        x_mean = x.mean()
        y_mean = y.mean()
        denominator = np.sum((x - x_mean) ** 2)

        if denominator == 0:
            return 0.0

        numerator = np.sum((x - x_mean) * (y - y_mean))
        return float(numerator / denominator)

    return series.rolling(window).apply(_slope, raw=True)


def compute_features(price: pd.Series) -> pd.DataFrame:
    """Build backward-looking technical features for one stock."""

    price = price.astype("float64")
    returns = price.pct_change()

    df = pd.DataFrame(index=price.index)

    df["Return1"] = returns.shift(1)

    ma5 = price.rolling(5).mean()
    ma20 = price.rolling(20).mean()

    df["MA5"] = ma5.shift(1)
    df["MA20"] = ma20.shift(1)
    df["MA5_Dev"] = (price - ma5).shift(1)
    df["Vol5"] = returns.rolling(5).std().shift(1)
    df["RSI14"] = compute_rsi(price).shift(1)

    ema12 = price.ewm(span=12, adjust=False).mean()
    ema26 = price.ewm(span=26, adjust=False).mean()
    df["MACD"] = (ema12 - ema26).shift(1)

    df["Lag1"] = returns.shift(1)
    df["Lag2"] = returns.shift(2)
    df["Lag3"] = returns.shift(3)

    previous_close = price.shift(1).replace(0, np.nan)
    for column in ["MA5", "MA20", "MA5_Dev", "MACD"]:
        df[column] = df[column] / previous_close

    df["PastRet5"] = price.pct_change(5).shift(1)
    df["PastRet10"] = price.pct_change(10).shift(1)
    df["PastRet20"] = price.pct_change(20).shift(1)

    df["AnnVol"] = (
        returns.rolling(VOL_LOOKBACK).std().shift(1)
        * np.sqrt(ANNUAL_BARS)
    )

    df["MA20_raw"] = ma20
    df["MA_premium"] = price / df["MA20_raw"] - 1.0

    rolling_mean_20 = price.rolling(20).mean()
    rolling_std_20 = price.rolling(20).std()
    df["ZPrice"] = (
        (price - rolling_mean_20) / rolling_std_20
    ).shift(1)

    df["Trend20"] = rolling_slope(price, 20).shift(1)
    df["Trend50"] = rolling_slope(price, 50).shift(1)

    df["RetSkew20"] = returns.rolling(20).skew().shift(1)
    df["RetKurt20"] = returns.rolling(20).kurt().shift(1)

    for column in ["Return1", "Vol5", "RSI14", "ZPrice"]:
        df = add_lagged_window_features(df, column, TS_N_LAGS)

    df["Close"] = price
    return df


def add_cross_sectional_features(feature_frames: dict) -> dict:
    """Add same-date cross-sectional median, relative and rank features."""

    combined_frames = []

    for ticker, dataframe in feature_frames.items():
        local_frame = dataframe.copy()
        local_frame["Ticker"] = ticker
        local_frame = (
            local_frame
            .reset_index()
            .rename(columns={"index": "Date"})
        )
        combined_frames.append(local_frame)

    combined = pd.concat(combined_frames, ignore_index=True)
    grouped_by_date = combined.groupby("Date", group_keys=False)

    combined["XS_median_ret"] = (
        grouped_by_date["Return1"].transform("median")
    )
    combined["XS_median_vol"] = (
        grouped_by_date["AnnVol"].transform("median")
    )
    combined["XS_ret_rel"] = (
        combined["Return1"] - combined["XS_median_ret"]
    )
    combined["XS_vol_rel"] = (
        combined["AnnVol"] - combined["XS_median_vol"]
    )

    combined["XS_ret20_rank"] = (
        grouped_by_date["PastRet20"]
        .transform(lambda values: values.rank(method="average", pct=True))
    )
    combined["XS_vol_rank"] = (
        grouped_by_date["AnnVol"]
        .transform(lambda values: values.rank(method="average", pct=True))
    )

    output = {}

    for ticker, ticker_frame in combined.groupby("Ticker"):
        output[ticker] = (
            ticker_frame
            .drop(columns=["Ticker"])
            .set_index("Date")
            .sort_index()
        )

    return output


# -----------------------------------------------------------------------------
# MODEL HELPERS
# -----------------------------------------------------------------------------


def make_rf() -> RandomForestClassifier:
    """Construct the Random Forest used in the original strategy."""

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=7,
        random_state=42,
        n_jobs=-1,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
    )


def calibrate_prefit(
    model,
    X_cal,
    y_cal,
    sample_weight=None,
    method: str = "sigmoid",
):
    """Calibrate a fitted classifier when calibration has class variation."""

    if len(np.unique(y_cal)) < 2:
        return model

    calibrated_model = CalibratedClassifierCV(
        model,
        cv="prefit",
        method=method,
    )

    try:
        calibrated_model.fit(
            X_cal,
            y_cal,
            sample_weight=sample_weight,
        )
    except TypeError:
        calibrated_model.fit(X_cal, y_cal)

    return calibrated_model


# -----------------------------------------------------------------------------
# BLACK-SCHOLES HELPERS
# -----------------------------------------------------------------------------


def _phi(x: float) -> float:
    """Standard normal cumulative distribution function."""

    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _bs_price(
    S,
    K,
    T,
    sigma,
    r=0.0,
    q=0.0,
    is_call=True,
) -> float:
    """Calculate a Black-Scholes European call or put value."""

    S = float(max(S, 1e-12))
    K = float(max(K, 1e-12))
    T = float(max(T, 1e-6))
    sigma = float(max(sigma, 1e-6))
    r = float(r)
    q = float(q)

    d1 = (
        log(S / K)
        + (r - q + 0.5 * sigma * sigma) * T
    ) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    risk_free_discount = exp(-r * T)
    dividend_discount = exp(-q * T)

    if is_call:
        return float(
            dividend_discount * S * _phi(d1)
            - risk_free_discount * K * _phi(d2)
        )

    return float(
        risk_free_discount * K * _phi(-d2)
        - dividend_discount * S * _phi(-d1)
    )


# -----------------------------------------------------------------------------
# PERFORMANCE HELPERS
# -----------------------------------------------------------------------------


def max_drawdown(series: pd.Series) -> float:
    """Return the maximum peak-to-trough drawdown."""

    rolling_maximum = series.cummax()
    return float((series / rolling_maximum - 1.0).min())


def ann_sharpe(step_returns: pd.Series, steps_per_year: float) -> float:
    """Calculate annualized Sharpe using zero as the benchmark return."""

    returns = step_returns.dropna()
    if returns.empty:
        return np.nan

    standard_deviation = returns.std(ddof=0)
    if standard_deviation <= 0:
        return np.nan

    return float(
        returns.mean() * steps_per_year
        / (standard_deviation * np.sqrt(steps_per_year))
    )


def ann_sortino(step_returns: pd.Series, steps_per_year: float) -> float:
    """Calculate annualized Sortino ratio."""

    returns = step_returns.dropna()
    if returns.empty:
        return np.nan

    downside_returns = returns[returns < 0]
    downside_deviation = downside_returns.std(ddof=0)

    if pd.isna(downside_deviation) or downside_deviation <= 0:
        return np.nan

    return float(
        returns.mean() * steps_per_year
        / (downside_deviation * np.sqrt(steps_per_year))
    )


def summarize_nav_series(
    nav: pd.Series,
    periodic_returns: pd.Series,
    periods_per_year: float,
) -> dict:
    """Return a consistent set of performance statistics."""

    nav = nav.dropna().sort_index()
    periodic_returns = periodic_returns.dropna().sort_index()

    if nav.empty:
        return {
            "FinalNAV": np.nan,
            "TotalReturn": np.nan,
            "CAGR": np.nan,
            "MaxDrawdown": np.nan,
            "Sharpe": np.nan,
            "Sortino": np.nan,
        }

    initial_value = float(nav.iloc[0])
    final_value = float(nav.iloc[-1])
    elapsed_years = (nav.index[-1] - nav.index[0]).days / 365.25

    if initial_value > 0 and elapsed_years > 0:
        cagr = (final_value / initial_value) ** (1.0 / elapsed_years) - 1.0
    else:
        cagr = np.nan

    return {
        "FinalNAV": final_value,
        "TotalReturn": final_value / initial_value - 1.0,
        "CAGR": cagr,
        "MaxDrawdown": max_drawdown(nav),
        "Sharpe": ann_sharpe(periodic_returns, periods_per_year),
        "Sortino": ann_sortino(periodic_returns, periods_per_year),
    }


# -----------------------------------------------------------------------------
# TRADE SIMULATION HELPERS
# -----------------------------------------------------------------------------


def strategy_accepts_direction(strategy_name: str, direction: int) -> bool:
    """Return whether a portfolio is allowed to execute this original trade."""

    if strategy_name == "OriginalCallsAndPuts":
        return direction != 0
    if strategy_name == "CallsOnly":
        return direction > 0
    if strategy_name == "PutsOnly":
        return direction < 0
    raise ValueError(f"Unknown strategy: {strategy_name}")


def assign_strategy_budgets(
    original_candidates: list[dict],
    strategy_name: str,
    strategy_nav: float,
) -> list[dict]:
    """
    Assign premium budgets to the permitted subset of original candidates.

    The candidates, direction, exposure fraction and ordering all come from
    the original strategy. No replacement names are selected after filtering.
    Each portfolio independently sizes the permitted subset from its own NAV.
    """

    accepted = [
        candidate.copy()
        for candidate in original_candidates
        if strategy_accepts_direction(
            strategy_name,
            int(np.sign(candidate["exposure"])),
        )
        and abs(candidate["exposure"]) > 0
    ]

    if not accepted:
        return []

    active_count = len(accepted)
    capital_per_position = strategy_nav / active_count
    base_premium_budget = capital_per_position * PREMIUM_BUDGET_FRAC

    total_intended_premium = 0.0

    for candidate in accepted:
        intended_premium = (
            base_premium_budget * abs(candidate["exposure"])
        )
        single_trade_cap = MAX_PREMIUM_PER_TRADE * strategy_nav
        candidate["premium_budget"] = min(
            intended_premium,
            single_trade_cap,
        )
        total_intended_premium += candidate["premium_budget"]

    portfolio_premium_limit = PORTFOLIO_PREMIUM_CAP * strategy_nav

    if (
        total_intended_premium > portfolio_premium_limit
        and total_intended_premium > 0
    ):
        budget_scale = portfolio_premium_limit / total_intended_premium
        for candidate in accepted:
            candidate["premium_budget"] *= budget_scale

    return accepted


def simulate_option_trade(candidate: dict, premium_budget: float) -> dict:
    """Simulate one ATM call or put using the original strategy rules."""

    exposure = float(candidate["exposure"])
    position_direction = int(np.sign(exposure))
    testing_slice = candidate["testing_slice"]
    testing_ohlc = candidate["testing_ohlc"]

    if position_direction == 0 or premium_budget <= 0:
        return {
            "pnl": 0.0,
            "premium": 0.0,
            "traded": False,
            "is_call": None,
            "target_hit": False,
        }

    is_call = position_direction > 0
    entry_stock_price = float(testing_ohlc["Open"].iloc[0])
    strike = entry_stock_price

    if is_call:
        target_stock_price = (
            entry_stock_price * (1.0 + OPTION_EXIT_TARGET_PCT)
        )
    else:
        target_stock_price = (
            entry_stock_price * (1.0 - OPTION_EXIT_TARGET_PCT)
        )

    initial_time_to_expiry = HOLD_WIN / ANNUAL_BARS
    entry_volatility = max(
        float(testing_slice["AnnVol"].iloc[0]),
        1e-6,
    )

    entry_option_price = _bs_price(
        S=entry_stock_price,
        K=strike,
        T=initial_time_to_expiry,
        sigma=entry_volatility,
        r=RISK_FREE_RATE,
        q=DIV_YIELD,
        is_call=is_call,
    )

    raw_contracts = premium_budget / max(
        entry_option_price * OPTION_MULTIPLIER,
        1e-12,
    )

    # Preserve the original fractional-contract assumption.
    contracts = float(np.floor(raw_contracts * 1000.0) / 1000.0)

    if contracts <= 0 or entry_option_price <= 0:
        return {
            "pnl": 0.0,
            "premium": 0.0,
            "traded": False,
            "is_call": is_call,
            "target_hit": False,
        }

    actual_entry_premium = (
        entry_option_price * OPTION_MULTIPLIER * contracts
    )

    target_was_hit = False
    exit_bar_index = len(testing_ohlc) - 1

    if SELL_AT_TARGET:
        if is_call:
            target_hit_mask = (
                testing_ohlc["High"].to_numpy(dtype=float)
                >= target_stock_price
            )
        else:
            target_hit_mask = (
                testing_ohlc["Low"].to_numpy(dtype=float)
                <= target_stock_price
            )

        target_hit_indices = np.flatnonzero(target_hit_mask)

        if len(target_hit_indices) > 0:
            exit_bar_index = int(target_hit_indices[0])
            target_was_hit = True

    exit_date = testing_ohlc.index[exit_bar_index]

    if target_was_hit:
        exit_stock_price = target_stock_price
        elapsed_bars = exit_bar_index + 1
        remaining_bars = max(HOLD_WIN - elapsed_bars, 0)
        remaining_time_to_expiry = max(
            remaining_bars / ANNUAL_BARS,
            1e-6,
        )
    else:
        exit_stock_price = float(testing_ohlc["Close"].iloc[-1])
        remaining_time_to_expiry = 1e-6

    if STICKY_VOL:
        exit_volatility = entry_volatility
    else:
        exit_volatility = max(
            float(testing_slice["AnnVol"].iloc[exit_bar_index]),
            1e-6,
        )

    exit_option_price = _bs_price(
        S=exit_stock_price,
        K=strike,
        T=remaining_time_to_expiry,
        sigma=exit_volatility,
        r=RISK_FREE_RATE,
        q=DIV_YIELD,
        is_call=is_call,
    )

    fee_rate = OPTION_FEE_BPS / 10_000.0
    fees = (
        (entry_option_price + exit_option_price)
        * OPTION_MULTIPLIER
        * contracts
        * fee_rate
    )

    trade_pnl = (
        (exit_option_price - entry_option_price)
        * OPTION_MULTIPLIER
        * contracts
        - fees
    )

    return {
        "pnl": float(trade_pnl),
        "premium": float(actual_entry_premium),
        "traded": True,
        "is_call": bool(is_call),
        "target_hit": bool(target_was_hit),
        "ticker": candidate["ticker"],
        "exposure": exposure,
        "entry": entry_stock_price,
        "strike": strike,
        "target_price": target_stock_price,
        "exit_date": exit_date,
        "exit_underlying": exit_stock_price,
        "entry_option_price": entry_option_price,
        "exit_option_price": exit_option_price,
        "contracts": contracts,
    }


def simulate_strategy_step(
    strategy_name: str,
    original_candidates: list[dict],
    old_nav: float,
) -> dict:
    """Simulate one rolling window for one of the three option portfolios."""

    budgeted_candidates = assign_strategy_budgets(
        original_candidates,
        strategy_name,
        old_nav,
    )

    step_pnl = 0.0
    actual_premium = 0.0
    trades = []

    for candidate in budgeted_candidates:
        result = simulate_option_trade(
            candidate,
            candidate["premium_budget"],
        )

        step_pnl += result["pnl"]
        actual_premium += result["premium"]

        if result["traded"]:
            trades.append(result)

    new_nav = max(0.01 * INIT_NAV, old_nav + step_pnl)
    step_return = (new_nav - old_nav) / max(old_nav, 1e-12)

    return {
        "old_nav": old_nav,
        "new_nav": new_nav,
        "step_pnl": step_pnl,
        "step_return": step_return,
        "premium": actual_premium,
        "trade_count": len(trades),
        "trades": trades,
    }


# -----------------------------------------------------------------------------
# DATA DOWNLOAD AND PREPARATION
# -----------------------------------------------------------------------------


print(
    f"Downloading data for {len(TICKERS)} tickers "
    f"from Yahoo Finance..."
)

raw = yf.download(
    TICKERS,
    start=START,
    end=END,
    progress=False,
    group_by="ticker",
    auto_adjust=False,
)

if raw.empty:
    raise RuntimeError("No data was downloaded from Yahoo Finance.")

feat_by_tkr = {}
ohlc_by_tkr = {}
adjusted_ohlc_by_tkr = {}

for ticker in TICKERS:
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw[ticker]["Close"].dropna()
            open_price = raw[ticker]["Open"].reindex(close.index).astype(float)
            high = raw[ticker]["High"].reindex(close.index).astype(float)
            low = raw[ticker]["Low"].reindex(close.index).astype(float)
            adjusted_close = (
                raw[ticker]["Adj Close"]
                .reindex(close.index)
                .astype(float)
            )
        else:
            close = raw["Close"].dropna()
            open_price = raw["Open"].reindex(close.index).astype(float)
            high = raw["High"].reindex(close.index).astype(float)
            low = raw["Low"].reindex(close.index).astype(float)
            adjusted_close = (
                raw["Adj Close"].reindex(close.index).astype(float)
            )

        if close.empty:
            continue

        features = compute_features(close)
        features["FwdRet"] = (
            features["Close"].shift(-HOLD_WIN)
            / features["Close"]
            - 1.0
        )

        target = pd.Series(1, index=features.index, dtype=int)
        target.loc[features["FwdRet"] > UP_TARGET] = 2
        target.loc[features["FwdRet"] < DOWN_TARGET] = 0
        features["Target3"] = target
        features = features.dropna()

        ohlc = pd.DataFrame(
            {
                "Open": open_price,
                "High": high,
                "Low": low,
                "Close": close,
            }
        ).reindex(features.index).dropna()

        adjustment_factor = adjusted_close / close.replace(0, np.nan)
        adjusted_ohlc = pd.DataFrame(
            {
                "Open": open_price * adjustment_factor,
                "Close": adjusted_close,
            }
        ).reindex(features.index).dropna()

        enough_history = (
            len(features)
            >= TRAIN_WIN + PURGE_WIN + HOLD_WIN + 1
        )

        if enough_history and not ohlc.empty and not adjusted_ohlc.empty:
            feat_by_tkr[ticker] = features
            ohlc_by_tkr[ticker] = ohlc
            adjusted_ohlc_by_tkr[ticker] = adjusted_ohlc

    except Exception as error:
        if VERBOSE:
            print(f"Skipping {ticker}: {error}")

if not feat_by_tkr:
    raise RuntimeError(
        "No stock had enough usable history after feature preparation."
    )

feat_by_tkr = add_cross_sectional_features(feat_by_tkr)

master_dates = set()
for dataframe in feat_by_tkr.values():
    master_dates.update(dataframe.index)

dates = sorted(master_dates)

if len(dates) < TRAIN_WIN + PURGE_WIN + HOLD_WIN + 1:
    raise RuntimeError(
        "Not enough dates remained after constructing the master calendar."
    )

steps = list(
    range(
        0,
        len(dates) - TRAIN_WIN - PURGE_WIN - HOLD_WIN + 1,
        HOLD_WIN,
    )
)

print(f"Stepping through {len(steps)} rolling windows...")


# -----------------------------------------------------------------------------
# BACKTEST STATE
# -----------------------------------------------------------------------------


portfolio_navs = {
    strategy_name: INIT_NAV
    for strategy_name in STRATEGY_NAMES
}

nav_series = {
    strategy_name: []
    for strategy_name in STRATEGY_NAMES
}

step_return_series = {
    strategy_name: []
    for strategy_name in STRATEGY_NAMES
}

time_in_market_steps = {
    strategy_name: 0
    for strategy_name in STRATEGY_NAMES
}

# One shared exposure path is deliberately used. It is the exposure path that
# the original calls-and-puts strategy would have generated. CallsOnly and
# PutsOnly merely filter the resulting original trade list.
prev_exposures = {
    ticker: 0.0
    for ticker in feat_by_tkr
}

comparison_start_date = None
feature_cols = None

# Fixed-share equal-weight buy-and-hold benchmark state.
benchmark_tickers = []
benchmark_shares = {}
benchmark_nav_series = []

last_window_results = {}
last_trade_end_date = None
completed_steps = 0


# -----------------------------------------------------------------------------
# ROLLING BACKTEST
# -----------------------------------------------------------------------------


for step_start in tqdm(steps, desc="Portfolio"):
    training_start = step_start
    training_end = training_start + TRAIN_WIN

    purge_start = training_end
    purge_end = purge_start + PURGE_WIN

    testing_start = purge_end
    testing_end = testing_start + HOLD_WIN

    trade_start_date = dates[testing_start]
    trade_end_date = dates[testing_end - 1]

    scored = []

    # ------------------------------------------------------------------
    # 1. TRAIN ONCE AND SCORE EACH STOCK ONCE
    # ------------------------------------------------------------------

    for ticker, dataframe in feat_by_tkr.items():
        try:
            training_slice = dataframe.loc[
                dates[training_start]:dates[training_end - 1]
            ]
            testing_slice = dataframe.loc[
                dates[testing_start]:dates[testing_end - 1]
            ]
            testing_ohlc = ohlc_by_tkr[ticker].loc[
                dates[testing_start]:dates[testing_end - 1]
            ]
        except Exception:
            continue

        if (
            len(training_slice) != TRAIN_WIN
            or len(testing_slice) != HOLD_WIN
            or len(testing_ohlc) != HOLD_WIN
        ):
            continue

        final_training_position = training_end - 1
        final_label_resolution_position = (
            final_training_position + HOLD_WIN
        )

        if final_label_resolution_position >= testing_start:
            raise RuntimeError(
                "Lookahead-protection failure: a training label overlaps "
                "the test window."
            )

        if feature_cols is None:
            excluded_columns = {
                "Target",
                "Target3",
                "Close",
                "FwdRet",
                "AnnVol",
                "MA20_raw",
                "MA_premium",
            }
            feature_cols = [
                column
                for column in training_slice.columns
                if column not in excluded_columns
            ]

        observation_numbers = np.arange(
            len(training_slice),
            dtype=float,
        )

        if USE_TIME_DECAY:
            half_life = max(1.0, float(DECAY_HALF_LIFE_STEPS))
            decay_rate = np.log(2.0) / half_life
            sample_weights = np.exp(
                decay_rate
                * (observation_numbers - observation_numbers.max())
            )
        else:
            sample_weights = np.ones(
                len(training_slice),
                dtype=float,
            )

        X_all = training_slice[feature_cols].values
        y_all = training_slice["Target3"].values.astype(int)

        split_index = max(
            10,
            int((1.0 - CALIB_FRAC) * len(training_slice)),
        )

        X_fit = X_all[:split_index]
        y_fit = y_all[:split_index]
        X_cal = X_all[split_index:]
        y_cal = y_all[split_index:]
        weights_fit = sample_weights[:split_index]
        weights_cal = sample_weights[split_index:]

        if np.unique(y_fit).size < 2:
            probability_up = 1.0 / 3.0
            probability_down = 1.0 / 3.0
        else:
            base_model = make_rf()

            try:
                base_model.fit(
                    X_fit,
                    y_fit,
                    sample_weight=weights_fit,
                )
            except TypeError:
                base_model.fit(X_fit, y_fit)

            if len(X_cal) >= 20 and np.unique(y_cal).size >= 2:
                model = calibrate_prefit(
                    base_model,
                    X_cal,
                    y_cal,
                    sample_weight=weights_cal,
                    method="sigmoid",
                )
            else:
                model = base_model

            probability_array = model.predict_proba(
                testing_slice[feature_cols].iloc[0:1]
            )[0]

            model_classes = getattr(model, "classes_", None)

            if model_classes is None:
                probability_map = {}
            else:
                probability_map = {
                    int(class_label): float(probability)
                    for class_label, probability in zip(
                        model_classes,
                        probability_array,
                    )
                }

            epsilon = 1e-6
            probability_down = float(
                np.clip(
                    probability_map.get(0, epsilon),
                    *CLIP_PROB,
                )
            )
            probability_up = float(
                np.clip(
                    probability_map.get(2, epsilon),
                    *CLIP_PROB,
                )
            )

        scored.append(
            {
                "ticker": ticker,
                "probability_up": probability_up,
                "probability_down": probability_down,
                "testing_slice": testing_slice,
                "testing_ohlc": testing_ohlc,
            }
        )

    if not scored:
        continue

    # ------------------------------------------------------------------
    # 2. INITIALIZE ALL PORTFOLIOS AT THE SAME FIRST DATE
    # ------------------------------------------------------------------

    if comparison_start_date is None:
        comparison_start_date = trade_start_date

        for strategy_name in STRATEGY_NAMES:
            nav_series[strategy_name].append(
                (comparison_start_date, INIT_NAV)
            )

        # Initialize the equal-weight buy-and-hold benchmark at the exact same
        # first-window opening date using adjusted Yahoo prices.
        for ticker, prices in adjusted_ohlc_by_tkr.items():
            if comparison_start_date not in prices.index:
                continue

            entry_price = float(
                prices.loc[comparison_start_date, "Open"]
            )

            if np.isfinite(entry_price) and entry_price > 0:
                benchmark_tickers.append(ticker)

        if not benchmark_tickers:
            raise RuntimeError(
                "The buy-and-hold benchmark could not be initialized at "
                "the first strategy window."
            )

        benchmark_entry_fee_rate = (
            BENCHMARK_ENTRY_FEE_BPS / 10_000.0
        )
        benchmark_investable_nav = (
            INIT_NAV * (1.0 - benchmark_entry_fee_rate)
        )
        benchmark_allocation = (
            benchmark_investable_nav / len(benchmark_tickers)
        )

        for ticker in benchmark_tickers:
            benchmark_entry_price = float(
                adjusted_ohlc_by_tkr[ticker]
                .loc[comparison_start_date, "Open"]
            )
            benchmark_shares[ticker] = (
                benchmark_allocation / benchmark_entry_price
            )

        benchmark_nav_series.append(
            (comparison_start_date, INIT_NAV)
        )

    # ------------------------------------------------------------------
    # 3. ORIGINAL STRATEGY SELECTS THE TOP-N ONCE
    # ------------------------------------------------------------------

    selection_count = min(TOP_N_TRADE, len(scored))

    top_selections = sorted(
        scored,
        key=lambda row: abs(
            row["probability_up"]
            - row["probability_down"]
        ),
        reverse=True,
    )[:selection_count]

    # ------------------------------------------------------------------
    # 4. CALCULATE THE ORIGINAL STRATEGY'S EXPOSURES ONCE
    # ------------------------------------------------------------------

    original_candidates = []

    for selection in top_selections:
        ticker = selection["ticker"]
        probability_up = selection["probability_up"]
        probability_down = selection["probability_down"]
        testing_slice = selection["testing_slice"]

        annualized_volatility = float(
            testing_slice["AnnVol"].iloc[0]
        )

        directional_probability = (
            probability_up - probability_down
        )

        if abs(directional_probability) < NEUTRAL_GAP:
            direction = 0
            strength = 0.0
        else:
            direction = int(np.sign(directional_probability))
            strength = min(
                1.0,
                abs(directional_probability) / 0.5,
            )

        if (
            np.isnan(annualized_volatility)
            or annualized_volatility <= 1e-8
            or direction == 0
        ):
            desired_exposure = 0.0
        else:
            volatility_denominator = annualized_volatility

            if annualized_volatility > VOL_GOV_CEIL:
                volatility_denominator = (
                    annualized_volatility
                    * (annualized_volatility / VOL_GOV_CEIL)
                )

            risk_scale = (
                TARGET_ANN_VOL_PER_TRADE
                / volatility_denominator
            )
            strength_boost = 0.5 + 0.5 * strength
            raw_exposure = (
                direction * risk_scale * strength_boost
            )
            desired_exposure = float(
                np.clip(
                    raw_exposure,
                    -MAX_ABS_EXPOSURE,
                    MAX_ABS_EXPOSURE,
                )
            )

        previous_exposure = prev_exposures.get(ticker, 0.0)
        exposure_change = np.clip(
            desired_exposure - previous_exposure,
            -MAX_ABS_EXPOSURE_CHANGE,
            MAX_ABS_EXPOSURE_CHANGE,
        )
        final_exposure = previous_exposure + exposure_change

        prev_exposures[ticker] = final_exposure

        candidate = selection.copy()
        candidate["exposure"] = float(final_exposure)
        original_candidates.append(candidate)

    # ------------------------------------------------------------------
    # 5. RUN THE CALL-ONLY PORTFOLIO
    # ------------------------------------------------------------------

    window_results = {}

    for strategy_name in STRATEGY_NAMES:
        result = simulate_strategy_step(
            strategy_name,
            original_candidates,
            portfolio_navs[strategy_name],
        )

        portfolio_navs[strategy_name] = result["new_nav"]
        window_results[strategy_name] = result

        nav_series[strategy_name].append(
            (trade_end_date, result["new_nav"])
        )
        step_return_series[strategy_name].append(
            (trade_end_date, result["step_return"])
        )

        if result["trade_count"] > 0:
            time_in_market_steps[strategy_name] += 1

    # Mark the fixed-share benchmark to market at this same step-end date.
    buy_hold_nav = 0.0

    for ticker in benchmark_tickers:
        prices = adjusted_ohlc_by_tkr[ticker]

        if trade_end_date not in prices.index:
            raise RuntimeError(
                f"Missing adjusted benchmark price for {ticker} on "
                f"{trade_end_date.date()}."
            )

        benchmark_close = float(
            prices.loc[trade_end_date, "Close"]
        )
        buy_hold_nav += (
            benchmark_shares[ticker] * benchmark_close
        )

    benchmark_nav_series.append(
        (trade_end_date, buy_hold_nav)
    )

    completed_steps += 1
    last_window_results = window_results
    last_trade_end_date = trade_end_date

    # ------------------------------------------------------------------
    # 6. PRINT BOTH NAVS AT EVERY COMPLETED STEP
    # ------------------------------------------------------------------

    calls_result = window_results["CallsOnly"]

    print(
        f"[{trade_end_date.date()}] "
        f"CallsOnly=${portfolio_navs['CallsOnly']:,.2f}  |  "
        f"BuyAndHold=${buy_hold_nav:,.2f}  |  "
        f"StepPnL={calls_result['step_pnl']:+,.2f}  |  "
        f"Calls={calls_result['trade_count']}"
    )

    if VERBOSE and LOG_BUDGETS:
        premium_fraction = (
            calls_result["premium"]
            / max(calls_result["old_nav"], 1e-12)
        )
        print(f"    Premium/prior NAV={premium_fraction:.2%}")


# -----------------------------------------------------------------------------
# RESULTS
# -----------------------------------------------------------------------------


if comparison_start_date is None or completed_steps == 0:
    print(
        "\nNo complete rolling windows were executed. "
        "Check data coverage and window settings."
    )
    raise SystemExit(0)

calls_nav = (
    pd.DataFrame(
        nav_series["CallsOnly"],
        columns=["Date", "CallsOnlyNAV"],
    )
    .set_index("Date")
    .sort_index()["CallsOnlyNAV"]
)

buy_hold_nav = (
    pd.DataFrame(
        benchmark_nav_series,
        columns=["Date", "BuyAndHoldNAV"],
    )
    .set_index("Date")
    .sort_index()["BuyAndHoldNAV"]
    .reindex(calls_nav.index)
)

if buy_hold_nav.empty or buy_hold_nav.isna().any():
    raise RuntimeError(
        "The step-by-step buy-and-hold NAV series is incomplete."
    )

periods_per_year = ANNUAL_BARS / HOLD_WIN

calls_stats = summarize_nav_series(
    calls_nav,
    calls_nav.pct_change().dropna(),
    periods_per_year,
)

buy_hold_stats = summarize_nav_series(
    buy_hold_nav,
    buy_hold_nav.pct_change().dropna(),
    periods_per_year,
)

summary_df = pd.DataFrame(
    {
        "CallsOnly": calls_stats,
        "BuyAndHold": buy_hold_stats,
    }
).T

summary_df["ExcessFinalNAV"] = (
    summary_df["FinalNAV"] - buy_hold_stats["FinalNAV"]
)

print(
    "\n=== CALL-ONLY OPTIONS STRATEGY VS BUY-AND-HOLD "
    "(PURGED ROLLING TEST) ==="
)
print(
    f"Comparison start: {comparison_start_date.date()} | "
    f"Comparison end: {calls_nav.index[-1].date()} | "
    f"Completed test windows: {completed_steps} | "
    f"Benchmark tickers: {len(benchmark_tickers)}"
)
print(
    f"Universe size: {len(TICKERS)} | "
    f"Original Top-N selection: {TOP_N_TRADE} | "
    f"Training bars: {TRAIN_WIN} | "
    f"Purge bars: {PURGE_WIN} | "
    f"Test bars: {HOLD_WIN}"
)
print(
    "Execution rule: trade only positive exposures from the original "
    "strategy; bearish and neutral exposures are ignored without replacement."
)

display_summary = summary_df.copy()

for column in ["TotalReturn", "CAGR", "MaxDrawdown"]:
    display_summary[column] = display_summary[column].map(
        lambda value: f"{value:.2%}" if pd.notnull(value) else "NA"
    )

for column in ["FinalNAV", "ExcessFinalNAV"]:
    display_summary[column] = display_summary[column].map(
        lambda value: f"${value:,.2f}" if pd.notnull(value) else "NA"
    )

for column in ["Sharpe", "Sortino"]:
    display_summary[column] = display_summary[column].map(
        lambda value: f"{value:.2f}" if pd.notnull(value) else "NA"
    )

print("\nPerformance comparison:")
print(display_summary.to_string())

calls_time_in_market = (
    time_in_market_steps["CallsOnly"]
    / max(completed_steps, 1)
)
print(f"\nCall-strategy time in market: {calls_time_in_market:.1%}")

comparison_nav_df = pd.DataFrame(
    {
        "CallsOnly": calls_nav,
        "BuyAndHold": buy_hold_nav,
    }
)

print("\nCalls-only and buy-and-hold NAV at every completed step:")
print(
    comparison_nav_df.to_string(
        float_format=lambda value: f"{value:,.2f}"
    )
)

comparison_nav_df.to_csv("calls_vs_buy_hold_nav.csv")
summary_df.to_csv("calls_vs_buy_hold_summary.csv")

print(
    "\nSaved:\n"
    "  calls_vs_buy_hold_nav.csv\n"
    "  calls_vs_buy_hold_summary.csv"
)


# -----------------------------------------------------------------------------
# FINAL WINDOW TRADE DETAILS
# -----------------------------------------------------------------------------


if last_window_results and last_trade_end_date is not None:
    print(
        f"\n=== FINAL SIMULATED WINDOW "
        f"(ending {last_trade_end_date.date()}) ==="
    )

    for strategy_name in STRATEGY_NAMES:
        result = last_window_results[strategy_name]

        print(
            f"\n{strategy_name}: "
            f"NAV=${result['new_nav']:,.2f} | "
            f"StepPnL={result['step_pnl']:+,.2f} | "
            f"Trades={result['trade_count']}"
        )

        if not result["trades"]:
            print("  No trades.")
            continue

        rows = []

        for trade in result["trades"]:
            rows.append(
                {
                    "Ticker": trade["ticker"],
                    "Action": "Call" if trade["is_call"] else "Put",
                    "ExposureFrac": trade["exposure"],
                    "PremiumUSD": trade["premium"],
                    "EntryPrice": trade["entry"],
                    "Strike": trade["strike"],
                    "TargetPrice": trade["target_price"],
                    "TargetHit": trade["target_hit"],
                    "ExitDate": trade["exit_date"],
                    "ExitUnderlying": trade["exit_underlying"],
                    "EntryOptionPrice": trade["entry_option_price"],
                    "ExitOptionPrice": trade["exit_option_price"],
                    "Contracts": trade["contracts"],
                    "PnL": trade["pnl"],
                }
            )

        trades_df = pd.DataFrame(rows)
        trades_df = trades_df.sort_values(
            ["ExposureFrac", "Ticker"],
            key=lambda column: (
                column.abs()
                if column.name == "ExposureFrac"
                else column
            ),
            ascending=[False, True],
        )

        with pd.option_context(
            "display.float_format",
            lambda value: f"{value:,.6f}",
        ):
            print(trades_df.to_string(index=False))
