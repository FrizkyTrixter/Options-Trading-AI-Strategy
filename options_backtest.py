#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Yahoo-only Equity Options Portfolio Backtester vs Buy-and-Hold
================================================================

Strategy
--------
- Download daily stock data from Yahoo Finance.
- Build backward-looking technical and cross-sectional features.
- Train a rolling Random Forest classifier.
- Purge 20 bars between training and trading so forward-return labels from
  the training set cannot overlap the out-of-sample trading window.
- Predict whether each stock will:
    0 = fall by more than DOWN_TARGET
    1 = remain between the two thresholds
    2 = rise by more than UP_TARGET
- Select the most confident stocks.
- Buy ATM calls for bullish predictions.
- Buy ATM puts for bearish predictions.
- Size positions using confidence, volatility and portfolio-level limits.
- Compare the options strategy with an equal-weight buy-and-hold benchmark
  invested across the same eligible stock universe.

Option exit rule
----------------
Calls:
    Sell as soon as the underlying stock reaches 10% above entry.

Puts:
    Sell as soon as the underlying stock reaches 10% below entry.

If the target is not reached:
    Hold the option until the end of HOLD_WIN.

Important daily-data limitation
-------------------------------
Daily OHLC data does not reveal the exact intraday path.

When a target is reached, this script assumes the underlying price at the
option sale is exactly the target price. This avoids using the later daily
close, which would introduce an optimistic assumption after the target was
already reached.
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


# Suppress non-critical warnings produced by external libraries.
warnings.filterwarnings("ignore")

# Ensure reproducibility where possible.
np.random.seed(42)


# ───────────────────────── SETTINGS ─────────────────────────

# Historical data range.
START = "2022-01-01"
END = datetime.today().strftime("%Y-%m-%d")

# Rolling modeling windows.
#
# TRAIN_WIN is the number of fully labelled observations used to fit and
# calibrate the model. HOLD_WIN is both the prediction horizon and the option
# holding period. Because each training label looks HOLD_WIN bars forward, a
# purge gap of the same length is required between training and trading.
TRAIN_WIN = 200
HOLD_WIN = 20
PURGE_WIN = HOLD_WIN

# Initial portfolio value used by both the strategy and benchmark.
INIT_NAV = 10_000.0

# Buy-and-hold benchmark settings.
#
# The benchmark invests equal dollar amounts in every eligible ticker at the
# first strategy window's opening price, then never rebalances. Adjusted Yahoo
# prices are used so splits and cash distributions are reflected.
BENCHMARK_ENTRY_FEE_BPS = 0.0

# Classification thresholds.
#
# These thresholds determine the training labels.
UP_TARGET = 0.05
DOWN_TARGET = -0.05

# Early option exit threshold.
#
# A call exits when the stock reaches:
#     entry price × 1.10
#
# A put exits when the stock reaches:
#     entry price × 0.90
OPTION_EXIT_TARGET_PCT = 0.10

# Enable or disable the early target exit rule.
SELL_AT_TARGET = True


# ─────────────────────── RECENCY WEIGHTING ───────────────────────

USE_TIME_DECAY = True

# Number of observations after which a sample receives half the weight
# of the most recent training observation.
DECAY_HALF_LIFE_STEPS = 120


# ─────────────────────── EXPOSURE CONTROLS ───────────────────────

# Maximum absolute directional exposure assigned to one stock.
MAX_ABS_EXPOSURE = 0.90

# Desired annualized volatility contribution per trade.
TARGET_ANN_VOL_PER_TRADE = 0.35

# Predictions inside this probability gap are treated as neutral.
NEUTRAL_GAP = 0.10

# Maximum change in a stock's exposure between consecutive windows.
MAX_ABS_EXPOSURE_CHANGE = 0.15

# Volatility-governor threshold.
VOL_GOV_CEIL = 1.20


# ───────────────────── OPTION PREMIUM SIZING ─────────────────────

# Base premium budget as a fraction of allocated capital.
PREMIUM_BUDGET_FRAC = 0.25

# Maximum premium spent on one stock as a fraction of portfolio NAV.
MAX_PREMIUM_PER_TRADE = 0.10

# Maximum total premium deployed as a fraction of portfolio NAV.
PORTFOLIO_PREMIUM_CAP = 0.40


# ───────────────────────── OPTION PRICING ─────────────────────────

RISK_FREE_RATE = 0.00
DIV_YIELD = 0.00

# True:
#     Keep entry volatility constant when valuing the option at exit.
#
# False:
#     Use the historical volatility estimate available at the exit bar.
STICKY_VOL = True

# Standard US equity option contract multiplier.
OPTION_MULTIPLIER = 100

# Option fees in basis points of premium on both entry and exit.
OPTION_FEE_BPS = 20.0


# ───────────────────────── MODEL SETTINGS ─────────────────────────

# Prevent extreme probabilities from producing extreme conviction.
CLIP_PROB = (0.02, 0.98)

# Number of stocks selected during each trading window.
TOP_N_TRADE = 6

VERBOSE = True
LOG_BUDGETS = True

# Trading-day annualization assumptions.
ANNUAL_BARS = 252

# Lookback used for historical volatility.
VOL_LOOKBACK = 30

# Fraction of the rolling training window used for probability calibration.
CALIB_FRAC = 0.20

# Number of lagged observations created for selected time-series features.
TS_N_LAGS = 20


# ───────────────────────── UNIVERSE ─────────────────────────

def get_stock_universe():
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


# ───────────────────────── FEATURE HELPERS ─────────────────────────

def compute_rsi(series: pd.Series, n: int = 14) -> pd.Series:
    """Calculate the simple rolling Relative Strength Index."""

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
    """
    Create lagged versions of a feature.

    For example:

        Return1_lag1
        Return1_lag2
        ...
        Return1_lag20
    """

    for lag_number in range(1, n_lags + 1):
        df[f"{column}_lag{lag_number}"] = df[column].shift(lag_number)

    return df


def rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """
    Calculate the rolling linear-regression slope of a series.

    The dependent variable is the supplied series and the independent
    variable is the position inside the rolling window.
    """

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
    """
    Build backward-looking technical features for one stock.

    Most indicators are shifted by one trading bar so that a prediction
    made before the next market open only uses information available from
    completed prior bars.
    """

    price = price.astype("float64")
    returns = price.pct_change()

    df = pd.DataFrame(index=price.index)

    # Previous completed daily return.
    df["Return1"] = returns.shift(1)

    # Moving averages.
    ma5 = price.rolling(5).mean()
    ma20 = price.rolling(20).mean()

    df["MA5"] = ma5.shift(1)
    df["MA20"] = ma20.shift(1)

    # Difference between price and its short moving average.
    df["MA5_Dev"] = (price - ma5).shift(1)

    # Short-term realized volatility.
    df["Vol5"] = returns.rolling(5).std().shift(1)

    # RSI.
    df["RSI14"] = compute_rsi(price).shift(1)

    # MACD.
    ema12 = price.ewm(span=12, adjust=False).mean()
    ema26 = price.ewm(span=26, adjust=False).mean()

    df["MACD"] = (ema12 - ema26).shift(1)

    # Explicit return lags.
    df["Lag1"] = returns.shift(1)
    df["Lag2"] = returns.shift(2)
    df["Lag3"] = returns.shift(3)

    # Normalize price-level indicators by the previous close.
    previous_close = price.shift(1).replace(0, np.nan)

    for column in ["MA5", "MA20", "MA5_Dev", "MACD"]:
        df[column] = df[column] / previous_close

    # Backward-looking multi-period returns.
    df["PastRet5"] = price.pct_change(5).shift(1)
    df["PastRet10"] = price.pct_change(10).shift(1)
    df["PastRet20"] = price.pct_change(20).shift(1)

    # Annualized historical volatility.
    df["AnnVol"] = (
        returns.rolling(VOL_LOOKBACK).std().shift(1)
        * np.sqrt(ANNUAL_BARS)
    )

    # Stored auxiliary columns.
    #
    # These are excluded from the model feature list below.
    df["MA20_raw"] = ma20
    df["MA_premium"] = price / df["MA20_raw"] - 1.0

    # Twenty-day z-score of the stock price.
    rolling_mean_20 = price.rolling(20).mean()
    rolling_std_20 = price.rolling(20).std()

    df["ZPrice"] = (
        (price - rolling_mean_20) / rolling_std_20
    ).shift(1)

    # Rolling trend slopes.
    df["Trend20"] = rolling_slope(price, 20).shift(1)
    df["Trend50"] = rolling_slope(price, 50).shift(1)

    # Shape of the return distribution.
    df["RetSkew20"] = returns.rolling(20).skew().shift(1)
    df["RetKurt20"] = returns.rolling(20).kurt().shift(1)

    # Expanded lag windows.
    df = add_lagged_window_features(
        df,
        "Return1",
        TS_N_LAGS,
    )

    df = add_lagged_window_features(
        df,
        "Vol5",
        TS_N_LAGS,
    )

    df = add_lagged_window_features(
        df,
        "RSI14",
        TS_N_LAGS,
    )

    df = add_lagged_window_features(
        df,
        "ZPrice",
        TS_N_LAGS,
    )

    # Preserve the actual close for labels and simulation.
    df["Close"] = price

    return df


# ───────────────────────── PERFORMANCE HELPERS ─────────────────────────

def max_drawdown(series: pd.Series) -> float:
    """Return the maximum peak-to-trough portfolio drawdown."""

    rolling_maximum = series.cummax()
    drawdowns = series / rolling_maximum - 1.0

    return float(drawdowns.min())


def ann_sharpe(
    step_returns: pd.Series,
    steps_per_year: float,
) -> float:
    """Calculate an annualized Sharpe ratio using zero as the benchmark."""

    returns = step_returns.dropna()

    if returns.empty:
        return np.nan

    mean_return = returns.mean()
    standard_deviation = returns.std(ddof=0)

    if standard_deviation <= 0:
        return np.nan

    return float(
        mean_return
        * steps_per_year
        / (
            standard_deviation
            * np.sqrt(steps_per_year)
        )
    )


def ann_sortino(
    step_returns: pd.Series,
    steps_per_year: float,
) -> float:
    """Calculate an annualized Sortino ratio."""

    returns = step_returns.dropna()

    if returns.empty:
        return np.nan

    downside_returns = returns[returns < 0]
    downside_deviation = downside_returns.std(ddof=0)

    if (
        pd.isna(downside_deviation)
        or downside_deviation <= 0
    ):
        return np.nan

    return float(
        returns.mean()
        * steps_per_year
        / (
            downside_deviation
            * np.sqrt(steps_per_year)
        )
    )


def summarize_nav_series(
    nav: pd.Series,
    periodic_returns: pd.Series,
    periods_per_year: float,
) -> dict:
    """Return a consistent set of performance statistics for a NAV series."""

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


def build_equal_weight_buy_and_hold(
    adjusted_ohlc_by_ticker: dict,
    start_date: pd.Timestamp,
    evaluation_dates: pd.Index,
    initial_nav: float,
) -> tuple[pd.Series, list[str]]:
    """Build a fixed-share, equal-weight buy-and-hold benchmark.

    Each eligible ticker receives the same dollar allocation at the adjusted
    opening price on ``start_date``. The resulting shares are held unchanged.
    Benchmark NAV is marked using adjusted closes on the strategy NAV dates.
    """

    eligible = []

    for ticker, prices in adjusted_ohlc_by_ticker.items():
        if start_date not in prices.index:
            continue

        required_dates = evaluation_dates.intersection(prices.index)

        if len(required_dates) != len(evaluation_dates):
            continue

        entry_price = float(prices.loc[start_date, "Open"])

        if np.isfinite(entry_price) and entry_price > 0:
            eligible.append(ticker)

    if not eligible:
        return pd.Series(dtype=float, name="BuyHoldNAV"), []

    entry_fee_rate = BENCHMARK_ENTRY_FEE_BPS / 10_000.0
    investable_nav = initial_nav * (1.0 - entry_fee_rate)
    allocation_per_ticker = investable_nav / len(eligible)

    shares = {}

    for ticker in eligible:
        entry_price = float(
            adjusted_ohlc_by_ticker[ticker].loc[start_date, "Open"]
        )
        shares[ticker] = allocation_per_ticker / entry_price

    values = []

    for date in evaluation_dates:
        total_value = 0.0

        for ticker in eligible:
            close_price = float(
                adjusted_ohlc_by_ticker[ticker].loc[date, "Close"]
            )
            total_value += shares[ticker] * close_price

        values.append(total_value)

    benchmark = pd.Series(
        values,
        index=evaluation_dates,
        name="BuyHoldNAV",
        dtype=float,
    )

    # At the exact first timestamp, both portfolios begin at the same stated
    # capital. The first close-to-close benchmark change is measured afterward.
    benchmark.iloc[0] = initial_nav

    return benchmark, eligible


# ───────────────────────── MODEL HELPERS ─────────────────────────

def make_rf() -> RandomForestClassifier:
    """Construct a new Random Forest classifier."""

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
    """
    Calibrate a model that was already fitted.

    If the calibration sample has only one target class, calibration is
    skipped because probability calibration requires class variation.
    """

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
        calibrated_model.fit(
            X_cal,
            y_cal,
        )

    return calibrated_model


# ───────────────────────── BLACK-SCHOLES HELPERS ─────────────────────────

def _phi(x: float) -> float:
    """Standard normal cumulative distribution function."""

    return 0.5 * (
        1.0
        + erf(x / sqrt(2.0))
    )


def _bs_price(
    S,
    K,
    T,
    sigma,
    r=0.0,
    q=0.0,
    is_call=True,
) -> float:
    """
    Calculate the Black-Scholes value of a European call or put.

    Parameters
    ----------
    S:
        Current stock price.

    K:
        Option strike.

    T:
        Remaining time to expiration in years.

    sigma:
        Annualized volatility.

    r:
        Annualized risk-free rate.

    q:
        Annualized dividend yield.

    is_call:
        True for a call and False for a put.
    """

    S = float(max(S, 1e-12))
    K = float(max(K, 1e-12))
    T = float(max(T, 1e-6))
    sigma = float(max(sigma, 1e-6))
    r = float(r)
    q = float(q)

    d1 = (
        log(S / K)
        + (
            r
            - q
            + 0.5 * sigma * sigma
        )
        * T
    ) / (
        sigma * sqrt(T)
    )

    d2 = d1 - sigma * sqrt(T)

    risk_free_discount = exp(-r * T)
    dividend_discount = exp(-q * T)

    if is_call:
        return float(
            dividend_discount
            * S
            * _phi(d1)
            - risk_free_discount
            * K
            * _phi(d2)
        )

    return float(
        risk_free_discount
        * K
        * _phi(-d2)
        - dividend_discount
        * S
        * _phi(-d1)
    )


# ───────────────────── CROSS-SECTIONAL FEATURES ─────────────────────

def add_cross_sectional_features(
    feature_frames: dict,
) -> dict:
    """
    Add same-date cross-sectional features across the stock universe.

    Features
    --------
    XS_median_ret:
        Median previous return across the universe.

    XS_median_vol:
        Median historical volatility across the universe.

    XS_ret_rel:
        Stock return minus the universe median.

    XS_vol_rel:
        Stock volatility minus the universe median.

    XS_ret20_rank:
        Percentile rank of the stock's prior 20-day return.

    XS_vol_rank:
        Percentile rank of the stock's historical volatility.
    """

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

    combined = pd.concat(
        combined_frames,
        ignore_index=True,
    )

    grouped_by_date = combined.groupby(
        "Date",
        group_keys=False,
    )

    combined["XS_median_ret"] = (
        grouped_by_date["Return1"]
        .transform("median")
    )

    combined["XS_median_vol"] = (
        grouped_by_date["AnnVol"]
        .transform("median")
    )

    combined["XS_ret_rel"] = (
        combined["Return1"]
        - combined["XS_median_ret"]
    )

    combined["XS_vol_rel"] = (
        combined["AnnVol"]
        - combined["XS_median_vol"]
    )

    def percentile_rank(values: pd.Series) -> pd.Series:
        return values.rank(
            method="average",
            pct=True,
        )

    combined["XS_ret20_rank"] = (
        grouped_by_date["PastRet20"]
        .transform(percentile_rank)
    )

    combined["XS_vol_rank"] = (
        grouped_by_date["AnnVol"]
        .transform(percentile_rank)
    )

    output = {}

    for ticker, ticker_frame in combined.groupby("Ticker"):
        local_frame = (
            ticker_frame
            .drop(columns=["Ticker"])
            .set_index("Date")
            .sort_index()
        )

        output[ticker] = local_frame

    return output


# ───────────────────────── DATA DOWNLOAD ─────────────────────────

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
    raise RuntimeError(
        "No data was downloaded from Yahoo Finance."
    )


# ───────────────────────── DATA PREPARATION ─────────────────────────

feat_by_tkr = {}
ohlc_by_tkr = {}
adjusted_ohlc_by_tkr = {}

for ticker in TICKERS:
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw[ticker]["Close"].dropna()

            open_price = (
                raw[ticker]["Open"]
                .reindex(close.index)
                .astype("float64")
            )

            high = (
                raw[ticker]["High"]
                .reindex(close.index)
                .astype("float64")
            )

            low = (
                raw[ticker]["Low"]
                .reindex(close.index)
                .astype("float64")
            )

            adjusted_close = (
                raw[ticker]["Adj Close"]
                .reindex(close.index)
                .astype("float64")
            )

        else:
            close = raw["Close"].dropna()

            open_price = (
                raw["Open"]
                .reindex(close.index)
                .astype("float64")
            )

            high = (
                raw["High"]
                .reindex(close.index)
                .astype("float64")
            )

            low = (
                raw["Low"]
                .reindex(close.index)
                .astype("float64")
            )

            adjusted_close = (
                raw["Adj Close"]
                .reindex(close.index)
                .astype("float64")
            )

        if close.empty:
            continue

        features = compute_features(close)

        # Forward return used only to construct the classification label.
        features["FwdRet"] = (
            features["Close"].shift(-HOLD_WIN)
            / features["Close"]
            - 1.0
        )

        # Default class:
        #     1 = neither threshold reached at the final horizon.
        target = pd.Series(
            1,
            index=features.index,
            dtype=int,
        )

        # Bullish class.
        target.loc[
            features["FwdRet"] > UP_TARGET
        ] = 2

        # Bearish class.
        target.loc[
            features["FwdRet"] < DOWN_TARGET
        ] = 0

        features["Target3"] = target

        # Remove rows that cannot be used because of feature or label NaNs.
        features = features.dropna()

        ohlc = pd.DataFrame(
            {
                "Open": open_price,
                "High": high,
                "Low": low,
                "Close": close,
            }
        )

        ohlc = (
            ohlc
            .reindex(features.index)
            .dropna()
        )

        # Derive adjusted OHLC values using Yahoo's adjustment factor. This is
        # used only by the buy-and-hold total-return benchmark.
        adjustment_factor = (
            adjusted_close / close.replace(0, np.nan)
        )

        adjusted_ohlc = pd.DataFrame(
            {
                "Open": open_price * adjustment_factor,
                "Close": adjusted_close,
            }
        )

        adjusted_ohlc = (
            adjusted_ohlc
            .reindex(features.index)
            .dropna()
        )

        enough_history = (
            len(features)
            >= TRAIN_WIN + PURGE_WIN + HOLD_WIN + 1
        )

        if (
            enough_history
            and not ohlc.empty
            and not adjusted_ohlc.empty
        ):
            feat_by_tkr[ticker] = features
            ohlc_by_tkr[ticker] = ohlc
            adjusted_ohlc_by_tkr[ticker] = adjusted_ohlc

    except Exception as error:
        if VERBOSE:
            print(
                f"Skipping {ticker} because data preparation failed: "
                f"{error}"
            )


if not feat_by_tkr:
    raise RuntimeError(
        "No stock had enough usable history after feature preparation."
    )


# Add universe-relative features after individual feature construction.
feat_by_tkr = add_cross_sectional_features(
    feat_by_tkr
)


# Store each stock's previous exposure so exposure changes can be limited.
prev_exposures = {
    ticker: 0.0
    for ticker in feat_by_tkr
}


# Build a combined trading calendar.
master_dates = set()

for dataframe in feat_by_tkr.values():
    master_dates.update(dataframe.index)

dates = sorted(master_dates)

if len(dates) < TRAIN_WIN + PURGE_WIN + HOLD_WIN + 1:
    raise RuntimeError(
        "Not enough dates remained after constructing the master calendar."
    )


# ───────────────────────── BACKTEST STATE ─────────────────────────

portfolio_nav = INIT_NAV

nav_series = []
step_ret_series = []
comparison_start_date = None

# Buy-and-hold state is initialized at the first executable strategy window.
# It is then marked to market at EVERY completed backtest step so both NAVs
# can be printed side by side inside the rolling loop.
benchmark_tickers = []
benchmark_shares = {}
benchmark_nav_series = []

feature_cols = None

# Advance by one full holding window after each rebalance.
#
# Each step contains:
#     TRAIN_WIN fully labelled training observations
#     PURGE_WIN bars during which the newest training labels resolve
#     HOLD_WIN out-of-sample trading bars
#
# The purge prevents a training target from using any close from the trading
# window. For example, the label on the final training row is known at the
# close immediately before the first test-window open.
steps = list(
    range(
        0,
        len(dates) - TRAIN_WIN - PURGE_WIN - HOLD_WIN + 1,
        HOLD_WIN,
    )
)

print(
    f"Stepping through {len(steps)} rolling windows..."
)


# Per-stock performance statistics.
per_asset = {
    ticker: {
        "wins": 0,
        "trades": 0,
        "call_wins": 0,
        "call_trades": 0,
        "put_wins": 0,
        "put_trades": 0,
        "target_hits": 0,
    }
    for ticker in feat_by_tkr
}


time_in_market_steps = 0
total_steps = 0

fee_rate_opt = OPTION_FEE_BPS / 10_000.0

last_actions_rows = []
last_te = None
last_notes = {}


# ───────────────────────── PORTFOLIO BACKTEST ─────────────────────────

for step_start in tqdm(
    steps,
    desc="Portfolio",
):
    training_start = step_start
    training_end = training_start + TRAIN_WIN

    # IMPORTANT: purge the next HOLD_WIN bars. The target attached to a
    # training row uses the close HOLD_WIN bars later, so these bars must pass
    # before the simulated trade can begin. This guarantees that every label
    # used by both the Random Forest and the probability calibrator was fully
    # observable before the first test-window open.
    purge_start = training_end
    purge_end = purge_start + PURGE_WIN

    testing_start = purge_end
    testing_end = testing_start + HOLD_WIN

    trade_start_date = dates[testing_start]
    trade_end_date = dates[testing_end - 1]

    total_steps += 1

    # ───────────────────── 1. SCORE EACH STOCK ─────────────────────

    scored = []

    for ticker, dataframe in feat_by_tkr.items():
        try:
            training_slice = dataframe.loc[
                dates[training_start]:
                dates[training_end - 1]
            ]

            testing_slice = dataframe.loc[
                dates[testing_start]:
                dates[testing_end - 1]
            ]

            testing_ohlc = ohlc_by_tkr[ticker].loc[
                dates[testing_start]:
                dates[testing_end - 1]
            ]

        except Exception:
            continue

        # Require complete windows for this stock.
        if (
            len(training_slice) != TRAIN_WIN
            or len(testing_slice) != HOLD_WIN
            or len(testing_ohlc) != HOLD_WIN
        ):
            continue

        # Defensive timing check. The final training label looks HOLD_WIN bars
        # ahead. Its resolution date must be strictly before the first trade
        # date; otherwise the window would contain lookahead leakage.
        final_training_position = training_end - 1
        final_label_resolution_position = (
            final_training_position + HOLD_WIN
        )

        if final_label_resolution_position >= testing_start:
            raise RuntimeError(
                "Lookahead-protection failure: a training label overlaps "
                "the test window."
            )

        # Establish the model feature list once.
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

        # Construct recency weights.
        observation_numbers = np.arange(
            len(training_slice),
            dtype=float,
        )

        if USE_TIME_DECAY:
            half_life = max(
                1.0,
                float(DECAY_HALF_LIFE_STEPS),
            )

            decay_rate = np.log(2.0) / half_life

            sample_weights = np.exp(
                decay_rate
                * (
                    observation_numbers
                    - observation_numbers.max()
                )
            )

        else:
            sample_weights = np.ones(
                len(training_slice),
                dtype=float,
            )

        X_all = training_slice[feature_cols].values
        y_all = (
            training_slice["Target3"]
            .values
            .astype(int)
        )

        # Preserve the most recent portion of the training window for
        # probability calibration.
        split_index = max(
            10,
            int(
                (1.0 - CALIB_FRAC)
                * len(training_slice)
            ),
        )

        X_fit = X_all[:split_index]
        y_fit = y_all[:split_index]

        X_cal = X_all[split_index:]
        y_cal = y_all[split_index:]

        weights_fit = sample_weights[:split_index]
        weights_cal = sample_weights[split_index:]

        if np.unique(y_fit).size < 2:
            # A classifier cannot meaningfully learn direction when the
            # training sample contains only one class.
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
                base_model.fit(
                    X_fit,
                    y_fit,
                )

            if (
                len(X_cal) >= 20
                and np.unique(y_cal).size >= 2
            ):
                model = calibrate_prefit(
                    base_model,
                    X_cal,
                    y_cal,
                    sample_weight=weights_cal,
                    method="sigmoid",
                )
            else:
                model = base_model

            # Predict using the first feature row in the holding window.
            probability_array = model.predict_proba(
                testing_slice[feature_cols].iloc[0:1]
            )[0]

            model_classes = getattr(
                model,
                "classes_",
                None,
            )

            if model_classes is None:
                probability_map = {}
            else:
                probability_map = {
                    int(class_label): float(probability)
                    for class_label, probability
                    in zip(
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
            (
                ticker,
                probability_up,
                probability_down,
                testing_slice,
                testing_ohlc,
            )
        )

    if not scored:
        continue

    # Record the common starting point once. Including the initial NAV fixes
    # the former CAGR and drawdown measurement omission and gives the strategy
    # and benchmark identical start capital and start date.
    if comparison_start_date is None:
        comparison_start_date = trade_start_date
        nav_series.append((comparison_start_date, INIT_NAV))

        # Establish the fixed-share, equal-weight buy-and-hold portfolio at
        # the same first-window opening date and with the same initial NAV.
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

        entry_fee_rate = BENCHMARK_ENTRY_FEE_BPS / 10_000.0
        investable_benchmark_nav = INIT_NAV * (1.0 - entry_fee_rate)
        benchmark_allocation = (
            investable_benchmark_nav / len(benchmark_tickers)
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


    # ───────────────────── 2. SELECT TOP CONVICTIONS ─────────────────────

    selection_count = min(
        TOP_N_TRADE,
        len(scored),
    )

    top_selections = sorted(
        scored,
        key=lambda row: abs(
            row[1] - row[2]
        ),
        reverse=True,
    )[:selection_count]


    # ───────────────────── 3. DETERMINE EXPOSURES ─────────────────────

    proposed_exposures = []

    for (
        ticker,
        probability_up,
        probability_down,
        testing_slice,
        testing_ohlc,
    ) in top_selections:

        if "AnnVol" in testing_slice.columns:
            annualized_volatility = float(
                testing_slice["AnnVol"].iloc[0]
            )
        else:
            annualized_volatility = np.nan

        directional_probability = (
            probability_up
            - probability_down
        )

        if abs(directional_probability) < NEUTRAL_GAP:
            direction = 0
            strength = 0.0
        else:
            direction = int(
                np.sign(directional_probability)
            )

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
                    * (
                        annualized_volatility
                        / VOL_GOV_CEIL
                    )
                )

            risk_scale = (
                TARGET_ANN_VOL_PER_TRADE
                / volatility_denominator
            )

            strength_boost = (
                0.5
                + 0.5 * strength
            )

            raw_exposure = (
                direction
                * risk_scale
                * strength_boost
            )

            desired_exposure = float(
                np.clip(
                    raw_exposure,
                    -MAX_ABS_EXPOSURE,
                    MAX_ABS_EXPOSURE,
                )
            )

        previous_exposure = prev_exposures.get(
            ticker,
            0.0,
        )

        exposure_change = np.clip(
            desired_exposure - previous_exposure,
            -MAX_ABS_EXPOSURE_CHANGE,
            MAX_ABS_EXPOSURE_CHANGE,
        )

        final_exposure = (
            previous_exposure
            + exposure_change
        )

        proposed_exposures.append(
            (
                ticker,
                probability_up,
                probability_down,
                testing_slice,
                testing_ohlc,
                final_exposure,
            )
        )


    # ───────────────────── 4. ASSIGN PREMIUM BUDGETS ─────────────────────

    active_count = max(
        1,
        sum(
            1
            for (
                _ticker,
                _probability_up,
                _probability_down,
                _testing_slice,
                _testing_ohlc,
                exposure,
            ) in proposed_exposures
            if abs(exposure) > 0
        ),
    )

    capital_per_position = (
        portfolio_nav
        / active_count
    )

    base_premium_budget = (
        capital_per_position
        * PREMIUM_BUDGET_FRAC
    )

    budgeted_exposures = []
    total_intended_premium = 0.0

    for (
        ticker,
        probability_up,
        probability_down,
        testing_slice,
        testing_ohlc,
        exposure,
    ) in proposed_exposures:

        intended_premium = (
            base_premium_budget
            * abs(exposure)
        )

        single_trade_cap = (
            MAX_PREMIUM_PER_TRADE
            * portfolio_nav
        )

        premium_budget = min(
            intended_premium,
            single_trade_cap,
        )

        budgeted_exposures.append(
            (
                ticker,
                probability_up,
                probability_down,
                testing_slice,
                testing_ohlc,
                exposure,
                premium_budget,
            )
        )

        total_intended_premium += premium_budget

    portfolio_premium_limit = (
        PORTFOLIO_PREMIUM_CAP
        * portfolio_nav
    )

    if (
        total_intended_premium
        > portfolio_premium_limit
        and total_intended_premium > 0
    ):
        budget_scale = (
            portfolio_premium_limit
            / total_intended_premium
        )

        exposures = []

        for (
            ticker,
            probability_up,
            probability_down,
            testing_slice,
            testing_ohlc,
            exposure,
            premium_budget,
        ) in budgeted_exposures:

            exposures.append(
                (
                    ticker,
                    probability_up,
                    probability_down,
                    testing_slice,
                    testing_ohlc,
                    exposure,
                    premium_budget * budget_scale,
                )
            )

        total_intended_premium = portfolio_premium_limit

    else:
        exposures = budgeted_exposures

    # Store the final directional exposures for the next rolling step.
    for (
        ticker,
        _probability_up,
        _probability_down,
        _testing_slice,
        _testing_ohlc,
        exposure,
        _premium_budget,
    ) in exposures:
        prev_exposures[ticker] = exposure

    if LOG_BUDGETS and VERBOSE:
        print(
            "  Premium deployed/NAV: "
            f"{total_intended_premium / portfolio_nav:.2f}×  "
            f"(per-trade cap={MAX_PREMIUM_PER_TRADE:.2f}× NAV, "
            f"portfolio cap={PORTFOLIO_PREMIUM_CAP:.2f}× NAV)"
        )


    # ───────────────────── 5. SIMULATE OPTION TRADES ─────────────────────

    step_pnl_sum = 0.0
    nonzero_positions = 0
    actual_premium_deployed = 0.0

    todays_map = {
        ticker: {
            "Action": "Flat",
            "ExposureFrac": 0.0,
            "PremiumUSD": 0.0,
            "Entry": np.nan,
            "Strike": np.nan,
            "TargetPrice": np.nan,
            "TargetHit": False,
            "ExitDate": pd.NaT,
            "ExitUnderlying": np.nan,
            "EntryOptionPrice": np.nan,
            "ExitOptionPrice": np.nan,
            "Contracts": 0.0,
            "PnL": 0.0,
        }
        for (
            ticker,
            _probability_up,
            _probability_down,
            _testing_slice,
            _testing_ohlc,
        ) in scored
    }

    for (
        ticker,
        probability_up,
        probability_down,
        testing_slice,
        testing_ohlc,
        exposure,
        premium_budget,
    ) in exposures:

        position_direction = int(
            np.sign(exposure)
        )

        entry_stock_price = float(
            testing_ohlc["Open"].iloc[0]
        )

        if (
            position_direction == 0
            or premium_budget <= 0
        ):
            todays_map[ticker]["Entry"] = entry_stock_price
            continue

        nonzero_positions += 1

        # Positive exposure buys a call.
        # Negative exposure buys a put.
        is_call = position_direction > 0

        # Options remain ATM at entry.
        strike = entry_stock_price

        # Calls exit after a +10% underlying move.
        #
        # Puts exit after a -10% underlying move.
        if is_call:
            target_stock_price = (
                entry_stock_price
                * (
                    1.0
                    + OPTION_EXIT_TARGET_PCT
                )
            )
        else:
            target_stock_price = (
                entry_stock_price
                * (
                    1.0
                    - OPTION_EXIT_TARGET_PCT
                )
            )

        # Initial option time to expiry.
        initial_time_to_expiry = (
            HOLD_WIN
            / ANNUAL_BARS
        )

        # Entry volatility uses the historical volatility estimate that
        # was available at the beginning of the holding window.
        entry_volatility = float(
            testing_slice["AnnVol"].iloc[0]
        )

        entry_volatility = max(
            entry_volatility,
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

        # Convert the dollar premium budget into option contracts.
        raw_contracts = (
            premium_budget
            / max(
                entry_option_price
                * OPTION_MULTIPLIER,
                1e-12,
            )
        )

        # Preserve the original fractional-contract assumption.
        contracts = float(
            np.floor(raw_contracts * 1000.0)
            / 1000.0
        )

        if (
            contracts <= 0
            or entry_option_price <= 0
        ):
            todays_map[ticker].update(
                {
                    "Entry": entry_stock_price,
                    "Strike": strike,
                    "TargetPrice": target_stock_price,
                }
            )
            continue

        actual_entry_premium = (
            entry_option_price
            * OPTION_MULTIPLIER
            * contracts
        )

        actual_premium_deployed += actual_entry_premium

        # ───────────────── EARLY TARGET DETECTION ─────────────────

        target_was_hit = False
        exit_bar_index = len(testing_ohlc) - 1

        if SELL_AT_TARGET:
            if is_call:
                # A call target is reached when the daily high is at least
                # 10% above the entry stock price.
                target_hit_mask = (
                    testing_ohlc["High"]
                    .to_numpy(dtype=float)
                    >= target_stock_price
                )
            else:
                # A put target is reached when the daily low is at least
                # 10% below the entry stock price.
                target_hit_mask = (
                    testing_ohlc["Low"]
                    .to_numpy(dtype=float)
                    <= target_stock_price
                )

            target_hit_indices = np.flatnonzero(
                target_hit_mask
            )

            if len(target_hit_indices) > 0:
                exit_bar_index = int(
                    target_hit_indices[0]
                )

                target_was_hit = True

        exit_date = testing_ohlc.index[
            exit_bar_index
        ]

        if target_was_hit:
            # Use exactly the trigger price rather than the day's close.
            #
            # This avoids assuming access to favorable price movement after
            # the target was reached.
            exit_stock_price = target_stock_price

            elapsed_bars = exit_bar_index + 1

            remaining_bars = max(
                HOLD_WIN - elapsed_bars,
                0,
            )

            remaining_time_to_expiry = max(
                remaining_bars / ANNUAL_BARS,
                1e-6,
            )

        else:
            # If no target is reached, hold until the final close.
            exit_stock_price = float(
                testing_ohlc["Close"].iloc[-1]
            )

            remaining_time_to_expiry = 1e-6

        # Determine the exit volatility assumption.
        if STICKY_VOL:
            exit_volatility = entry_volatility
        else:
            exit_volatility = float(
                testing_slice["AnnVol"].iloc[
                    exit_bar_index
                ]
            )

            exit_volatility = max(
                exit_volatility,
                1e-6,
            )

        # Value the option when it is sold.
        exit_option_price = _bs_price(
            S=exit_stock_price,
            K=strike,
            T=remaining_time_to_expiry,
            sigma=exit_volatility,
            r=RISK_FREE_RATE,
            q=DIV_YIELD,
            is_call=is_call,
        )

        # Fees are charged on both the entry and exit option premiums.
        fees = (
            (
                entry_option_price
                + exit_option_price
            )
            * OPTION_MULTIPLIER
            * contracts
            * fee_rate_opt
        )

        trade_pnl = (
            (
                exit_option_price
                - entry_option_price
            )
            * OPTION_MULTIPLIER
            * contracts
            - fees
        )

        step_pnl_sum += trade_pnl

        todays_map[ticker] = {
            "Action": (
                "Call"
                if is_call
                else "Put"
            ),
            "ExposureFrac": float(exposure),
            "PremiumUSD": float(actual_entry_premium),
            "Entry": float(entry_stock_price),
            "Strike": float(strike),
            "TargetPrice": float(target_stock_price),
            "TargetHit": bool(target_was_hit),
            "ExitDate": exit_date,
            "ExitUnderlying": float(exit_stock_price),
            "EntryOptionPrice": float(entry_option_price),
            "ExitOptionPrice": float(exit_option_price),
            "Contracts": float(contracts),
            "PnL": float(trade_pnl),
        }

        # Update per-stock statistics.
        asset_stats = per_asset[ticker]

        asset_stats["trades"] += 1

        if is_call:
            asset_stats["call_trades"] += 1
        else:
            asset_stats["put_trades"] += 1

        if target_was_hit:
            asset_stats["target_hits"] += 1

        if trade_pnl > 0:
            asset_stats["wins"] += 1

            if is_call:
                asset_stats["call_wins"] += 1
            else:
                asset_stats["put_wins"] += 1


    # ───────────────────── 6. UPDATE PORTFOLIO NAV ─────────────────────

    if nonzero_positions > 0:
        time_in_market_steps += 1

    old_nav = portfolio_nav

    portfolio_nav = max(
        0.01 * INIT_NAV,
        portfolio_nav + step_pnl_sum,
    )

    step_return = (
        portfolio_nav - old_nav
    ) / max(
        old_nav,
        1e-12,
    )

    nav_series.append(
        (
            trade_end_date,
            portfolio_nav,
        )
    )

    step_ret_series.append(
        (
            trade_end_date,
            step_return,
        )
    )

    # Mark the fixed-share buy-and-hold benchmark at this exact strategy
    # step-end date. This is deliberately done inside the loop so every
    # completed rolling window prints BOTH NAV values immediately.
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
            benchmark_shares[ticker]
            * benchmark_close
        )

    benchmark_nav_series.append(
        (
            trade_end_date,
            buy_hold_nav,
        )
    )

    if VERBOSE:
        premium_to_nav = (
            actual_premium_deployed
            / max(old_nav, 1e-12)
        )

        print(
            f"[{trade_end_date.date()}] "
            f"Strategy NAV=${portfolio_nav:,.2f}  |  "
            f"Buy & Hold NAV=${buy_hold_nav:,.2f}  |  "
            f"StepPnL={step_pnl_sum:+,.2f}  |  "
            f"Traded={nonzero_positions}  |  "
            f"Premium={premium_to_nav:.2f}× NAV"
        )

    # Preserve the final window's simulated trades for display.
    last_actions_rows = []

    for ticker in sorted(todays_map):
        row = todays_map[ticker]

        last_actions_rows.append(
            (
                ticker,
                row["Action"],
                row["ExposureFrac"],
                row["PremiumUSD"],
                row["Entry"],
                row["Strike"],
                row["TargetPrice"],
                row["TargetHit"],
                row["ExitDate"],
                row["ExitUnderlying"],
                row["EntryOptionPrice"],
                row["ExitOptionPrice"],
                row["Contracts"],
                row["PnL"],
            )
        )

    last_te = trade_end_date

    last_notes = {
        "PortfolioNAV": portfolio_nav,
        "ActualPremiumToNAV": (
            actual_premium_deployed
            / max(old_nav, 1e-12)
        ),
        "PerTradePremiumCap": MAX_PREMIUM_PER_TRADE,
        "PortfolioPremiumCap": PORTFOLIO_PREMIUM_CAP,
        "StickyVol": STICKY_VOL,
        "ExitTargetPct": OPTION_EXIT_TARGET_PCT,
    }


# ───────────────────────── RESULTS ─────────────────────────

nav_df = (
    pd.DataFrame(
        nav_series,
        columns=["Date", "NAV"],
    )
    .set_index("Date")
    .sort_index()
)

ret_df = (
    pd.DataFrame(
        step_ret_series,
        columns=["Date", "StepRet"],
    )
    .set_index("Date")
    .sort_index()
)

benchmark_nav_df = (
    pd.DataFrame(
        benchmark_nav_series,
        columns=["Date", "BuyHoldNAV"],
    )
    .set_index("Date")
    .sort_index()
)


if nav_df.empty or comparison_start_date is None:
    print(
        "\nNo portfolio NAV was produced. "
        "Check the data coverage and window sizes."
    )

else:
    # Use the exact same timestamps for both portfolios. The first timestamp is
    # the opening date of the first strategy window; subsequent timestamps are
    # the strategy's holding-window end dates.
    comparison_dates = nav_df.index

    benchmark_nav = (
        benchmark_nav_df["BuyHoldNAV"]
        .reindex(comparison_dates)
    )

    if benchmark_nav.empty or benchmark_nav.isna().any():
        raise RuntimeError(
            "The step-by-step buy-and-hold NAV series is incomplete."
        )

    # Window returns are measured from each NAV observation to the next.
    strategy_period_returns = nav_df["NAV"].pct_change().dropna()
    benchmark_period_returns = benchmark_nav.pct_change().dropna()

    periods_per_year = ANNUAL_BARS / HOLD_WIN

    strategy_stats = summarize_nav_series(
        nav_df["NAV"],
        strategy_period_returns,
        periods_per_year,
    )

    benchmark_stats = summarize_nav_series(
        benchmark_nav,
        benchmark_period_returns,
        periods_per_year,
    )

    comparison_df = pd.DataFrame(
        {
            "OptionsStrategy": strategy_stats,
            "BuyAndHold": benchmark_stats,
        }
    ).T

    comparison_df["ExcessFinalNAV"] = (
        comparison_df["FinalNAV"]
        - benchmark_stats["FinalNAV"]
    )

    time_in_market = time_in_market_steps / max(1, total_steps)

    print(
        "\n"
        "=== STRATEGY VS EQUAL-WEIGHT BUY-AND-HOLD "
        "(PURGED ROLLING TEST) ==="
    )

    print(
        f"Comparison start: {comparison_start_date.date()} | "
        f"Comparison end: {comparison_dates[-1].date()} | "
        f"Benchmark tickers: {len(benchmark_tickers)}"
    )

    print(
        f"Universe size: {len(TICKERS)} | "
        f"Top-N per step: {TOP_N_TRADE} | "
        f"Training bars: {TRAIN_WIN} | "
        f"Purge bars: {PURGE_WIN} | "
        f"Test bars: {HOLD_WIN} | "
        f"Completed test windows: {len(strategy_period_returns):,}"
    )

    display_comparison = comparison_df.copy()

    for column in [
        "TotalReturn",
        "CAGR",
        "MaxDrawdown",
    ]:
        display_comparison[column] = display_comparison[column].map(
            lambda value: f"{value:.2%}" if pd.notnull(value) else "NA"
        )

    for column in ["FinalNAV", "ExcessFinalNAV"]:
        display_comparison[column] = display_comparison[column].map(
            lambda value: f"${value:,.2f}" if pd.notnull(value) else "NA"
        )

    for column in ["Sharpe", "Sortino"]:
        display_comparison[column] = display_comparison[column].map(
            lambda value: f"{value:.2f}" if pd.notnull(value) else "NA"
        )

    print("\nPerformance comparison:")
    print(display_comparison.to_string())

    strategy_outperformance = (
        strategy_stats["FinalNAV"]
        - benchmark_stats["FinalNAV"]
    )

    print(
        "\nFinal-NAV difference versus buy-and-hold: "
        f"${strategy_outperformance:+,.2f}"
    )

    print(
        "Time in market "
        f"(steps with premium deployed): {time_in_market:.1%}"
    )

    comparison_nav_df = pd.DataFrame(
        {
            "OptionsStrategy": nav_df["NAV"],
            "BuyAndHold": benchmark_nav,
        }
    )

    print("\nStrategy and benchmark NAV at every completed step:")
    print(comparison_nav_df.to_string())


    # ───────────────────── PER-ASSET RESULTS ─────────────────────

    asset_result_rows = []

    for ticker, stats in per_asset.items():
        total_trades = stats["trades"]

        call_trades = stats["call_trades"]
        put_trades = stats["put_trades"]

        overall_hit_rate = (
            stats["wins"] / total_trades
            if total_trades > 0
            else np.nan
        )

        call_hit_rate = (
            stats["call_wins"] / call_trades
            if call_trades > 0
            else np.nan
        )

        put_hit_rate = (
            stats["put_wins"] / put_trades
            if put_trades > 0
            else np.nan
        )

        target_hit_rate = (
            stats["target_hits"] / total_trades
            if total_trades > 0
            else np.nan
        )

        asset_result_rows.append(
            (
                ticker,
                total_trades,
                overall_hit_rate,
                call_trades,
                call_hit_rate,
                put_trades,
                put_hit_rate,
                stats["target_hits"],
                target_hit_rate,
            )
        )

    hit_df = (
        pd.DataFrame(
            asset_result_rows,
            columns=[
                "Ticker",
                "Trades",
                "HitRate_All",
                "CallTrades",
                "HitRate_Call",
                "PutTrades",
                "HitRate_Put",
                "TargetHits",
                "TargetHitRate",
            ],
        )
        .sort_values(
            "HitRate_All",
            ascending=False,
        )
    )

    print(
        "\nPer-asset hit rates:"
    )

    if not hit_df.empty:
        percentage_formatters = {
            "HitRate_All": (
                lambda value:
                f"{value:.2%}"
                if pd.notnull(value)
                else "NA"
            ),
            "HitRate_Call": (
                lambda value:
                f"{value:.2%}"
                if pd.notnull(value)
                else "NA"
            ),
            "HitRate_Put": (
                lambda value:
                f"{value:.2%}"
                if pd.notnull(value)
                else "NA"
            ),
            "TargetHitRate": (
                lambda value:
                f"{value:.2%}"
                if pd.notnull(value)
                else "NA"
            ),
        }

        print(
            hit_df.to_string(
                index=False,
                formatters=percentage_formatters,
            )
        )

    else:
        print("No trades were executed.")

# ───────────────── FINAL WINDOW ACTIONS ─────────────────

if last_actions_rows:
    script_date = datetime.today().strftime(
        "%Y-%m-%d"
    )

    print(
        f"\n=== FINAL SIMULATED WINDOW — {script_date} "
        f"(window end: "
        f"{last_te.date() if last_te is not None else 'N/A'}) ==="
    )

    actions_df = pd.DataFrame(
        last_actions_rows,
        columns=[
            "Ticker",
            "Action",
            "ExposureFrac",
            "PremiumUSD",
            "EntryPrice",
            "Strike",
            "TargetPrice",
            "TargetHit",
            "ExitDate",
            "ExitUnderlying",
            "EntryOptionPrice",
            "ExitOptionPrice",
            "Contracts",
            "PnL",
        ],
    )

    actions_df["AbsoluteExposure"] = (
        actions_df["ExposureFrac"].abs()
    )

    actions_df = (
        actions_df
        .sort_values(
            [
                "AbsoluteExposure",
                "Ticker",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .drop(
            columns=["AbsoluteExposure"]
        )
    )

    print(
        f"Portfolio NAV: "
        f"${last_notes.get('PortfolioNAV', np.nan):,.2f} | "
        f"Premium / prior NAV: "
        f"{last_notes.get('ActualPremiumToNAV', np.nan):.2f}× | "
        f"Exit target: "
        f"{last_notes.get('ExitTargetPct', np.nan):.0%} | "
        f"Per-trade premium cap: "
        f"{last_notes.get('PerTradePremiumCap', np.nan):.2f}× NAV | "
        f"Portfolio premium cap: "
        f"{last_notes.get('PortfolioPremiumCap', np.nan):.2f}× NAV | "
        f"StickyVol="
        f"{last_notes.get('StickyVol', None)}"
    )

    with pd.option_context(
        "display.float_format",
        lambda value: (
            f"{value:,.6f}"
            if (
                isinstance(value, float)
                and abs(value) < 1000
            )
            else f"{value:,.2f}"
        ),
    ):
        print(
            actions_df.to_string(
                index=False
            )
        )

else:
    print(
        "\nNo rolling windows were executed. "
        "There was not enough usable data to form a complete "
        "training and holding cycle."
    )
