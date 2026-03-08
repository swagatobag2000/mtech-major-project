"""
data/preprocessing.py — Cleaning, Target Construction, Normalisation, Sequences
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Tuple, Dict, List, Optional
import warnings; warnings.filterwarnings("ignore")

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *


# ────────────────────────────────────────────────────────────────────────────
# 1. CLEANING
# ────────────────────────────────────────────────────────────────────────────

def clean_ohlcv(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """
    Five-step cleaning pipeline:
      1. Forward-fill gaps ≤ MISSING_FILL_LIMIT days
      2. OHLC consistency enforcement
      3. Log-return outlier Winsorisation
      4. Volume outlier clipping
      5. Trading-day index alignment
    """
    df = df.copy().sort_index()

    # 1. Forward-fill short gaps
    df = df.ffill(limit=MISSING_FILL_LIMIT)
    # Drop remaining NaN rows (at start or long gaps)
    df = df.dropna(subset=["open","high","low","close"])

    # 2. OHLC consistency: H ≥ max(O,C), L ≤ min(O,C)
    df["high"]  = df[["open","high","close"]].max(axis=1)
    df["low"]   = df[["open","low","close"]].min(axis=1)

    # 3. Winsorise log returns
    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()
    lo = np.percentile(log_ret, OUTLIER_LOWER_PCT)
    hi = np.percentile(log_ret, OUTLIER_UPPER_PCT)
    clipped = log_ret.clip(lo, hi)

    # Reconstruct close from clipped returns
    clean_close = df["close"].copy()
    for i, idx in enumerate(clipped.index):
        pos = df.index.get_loc(idx)
        prev_idx = df.index[pos - 1]
        clean_close.iloc[pos] = clean_close.iloc[pos-1] * np.exp(clipped.iloc[i])
    df["close"] = clean_close

    # 4. Volume outlier clipping (1st–99th pctile)
    if "volume" in df.columns:
        v1, v99 = df["volume"].quantile(0.01), df["volume"].quantile(0.99)
        df["volume"] = df["volume"].clip(v1, v99)

    # 5. Drop weekends / obvious non-trading rows
    df = df[df.index.weekday < 5]

    return df


def clean_all(daily_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    cleaned = {}
    for ticker, df in daily_data.items():
        c = clean_ohlcv(df, ticker)
        if len(c) >= MIN_TRADING_DAYS:
            cleaned[ticker] = c
        else:
            print(f"  ✗ {ticker}: only {len(c)} clean rows — dropped")
    print(f"  ✔ Cleaned: {len(cleaned)} tickers")
    return cleaned


# ────────────────────────────────────────────────────────────────────────────
# 2. TARGET VARIABLES
# ────────────────────────────────────────────────────────────────────────────

def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add forward-shifted log return (regression) and direction label (classification).
    row t contains TOMORROW's target — no leakage.
    """
    df = df.copy()
    # Raw log return at t+1 — regression target
    df["log_return"]  = np.log(df["close"] / df["close"].shift(1))
    df["target_reg"]  = df["log_return"].shift(-1)   # tomorrow's return
    # Binary direction — classification target
    df["target_cls"]  = (df["target_reg"] > 0).astype(int)
    return df


# ────────────────────────────────────────────────────────────────────────────
# 3. CHRONOLOGICAL SPLIT
# ────────────────────────────────────────────────────────────────────────────

def chronological_split(
    df: pd.DataFrame,
    train_r: float = TRAIN_RATIO,
    val_r:   float = VAL_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strict chronological train / validation / test split.
    Returns (train_df, val_df, test_df). No shuffling ever.
    """
    n = len(df)
    t1 = int(n * train_r)
    t2 = int(n * (train_r + val_r))
    return df.iloc[:t1].copy(), df.iloc[t1:t2].copy(), df.iloc[t2:].copy()


# ────────────────────────────────────────────────────────────────────────────
# 4. FEATURE NORMALISATION
# ────────────────────────────────────────────────────────────────────────────

# Features that are naturally bounded → MinMax
MINMAX_COLS = [
    "rsi","stoch_k","stoch_d","bb_pband","body_to_range",
    "upper_shadow_ratio","lower_shadow_ratio","candle_dir","pos_52w",
    "pfe_agg_signal","pfe_bull_str","pfe_bear_str","pfe_pat_count",
    "pfe_max_str","pfe_consistency","pfe_body_ratio","pfe_trend_align",
    "pattern_signal","pattern_strength",
]
# Volatility features → Robust (heavy-tailed)
ROBUST_COLS = [
    "parkinson_vol","garman_klass_vol","garch_vol",
    "vol_5","vol_10","vol_20","vol_60",
]

def fit_scalers(train_df: pd.DataFrame, feature_cols: List[str]) -> Dict:
    """Fit scalers on training data ONLY. Returns dict of fitted scalers."""
    scalers = {}
    for col in feature_cols:
        if col not in train_df.columns:
            continue
        vals = train_df[col].dropna().values.reshape(-1, 1)
        if col in MINMAX_COLS:
            sc = MinMaxScaler()
        elif col in ROBUST_COLS or "vol" in col.lower():
            sc = RobustScaler()
        else:
            sc = StandardScaler()
        sc.fit(vals)
        scalers[col] = sc
    return scalers


def apply_scalers(df: pd.DataFrame, scalers: Dict, feature_cols: List[str]) -> pd.DataFrame:
    """Apply pre-fitted scalers to a DataFrame. Fills NaN → 0 after scaling."""
    df = df.copy()
    for col in feature_cols:
        if col in scalers and col in df.columns:
            vals = df[col].fillna(0).values.reshape(-1, 1)
            df[col] = scalers[col].transform(vals).flatten()
    return df


# ────────────────────────────────────────────────────────────────────────────
# 5. SLIDING WINDOW TENSOR GENERATION
# ────────────────────────────────────────────────────────────────────────────

def make_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "target_cls",
    seq_len: int = SEQUENCE_LENGTH,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Produce (X, y, dates):
      X ∈ ℝ^{N × L × F}   (3-D input tensor)
      y ∈ ℝ^N              (target vector)
      dates = timestamps of each prediction point
    """
    data   = df[feature_cols].fillna(0).values  # (T, F)
    target = df[target_col].values               # (T,)
    dates  = df.index

    X, y, d = [], [], []
    for i in range(seq_len, len(data) - 1):
        X.append(data[i - seq_len : i])
        y.append(target[i])
        d.append(dates[i])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), pd.DatetimeIndex(d)


# ────────────────────────────────────────────────────────────────────────────
# 6. FULL PIPELINE FOR ONE TICKER
# ────────────────────────────────────────────────────────────────────────────

def prepare_ticker(
    df_raw: pd.DataFrame,
    feature_df: pd.DataFrame,   # already-engineered features from Layer 1
    feature_cols: List[str],
    target_col: str = "target_cls",
    seq_len: int = SEQUENCE_LENGTH,
) -> Dict:
    """
    Full preprocessing pipeline for one ticker.
    Returns dict with splits, sequences, scalers, dates.
    """
    # Targets already added in feature_df
    train_df, val_df, test_df = chronological_split(feature_df)

    # Fit scalers on train only
    scalers = fit_scalers(train_df, feature_cols)

    # Apply scalers
    train_sc = apply_scalers(train_df, scalers, feature_cols)
    val_sc   = apply_scalers(val_df,   scalers, feature_cols)
    test_sc  = apply_scalers(test_df,  scalers, feature_cols)

    # Make sequences
    X_tr, y_tr, d_tr = make_sequences(train_sc, feature_cols, target_col, seq_len)
    X_va, y_va, d_va = make_sequences(val_sc,   feature_cols, target_col, seq_len)
    X_te, y_te, d_te = make_sequences(test_sc,  feature_cols, target_col, seq_len)

    return {
        "X_train": X_tr, "y_train": y_tr, "dates_train": d_tr,
        "X_val":   X_va, "y_val":   y_va, "dates_val":   d_va,
        "X_test":  X_te, "y_test":  y_te, "dates_test":  d_te,
        "scalers": scalers,
        "feature_cols": feature_cols,
        "train_df": train_df, "val_df": val_df, "test_df": test_df,
        "split_info": {
            "train": (str(train_df.index[0].date()), str(train_df.index[-1].date()), len(train_df)),
            "val":   (str(val_df.index[0].date()),   str(val_df.index[-1].date()),   len(val_df)),
            "test":  (str(test_df.index[0].date()),  str(test_df.index[-1].date()),  len(test_df)),
        }
    }
