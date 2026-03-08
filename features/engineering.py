"""
features/engineering.py — 80+ Feature Engineering using ta Python Library
All ta functions + custom candle, volatility, regime, lag features.
"""

import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings("ignore")

try:
    import ta
    from ta import add_all_ta_features
    TA_AVAILABLE = True
except ImportError:
    TA_AVAILABLE = False
    print("  ⚠ ta library not found. Run: pip install ta")

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *


# ────────────────────────────────────────────────────────────────────────────
# TREND INDICATORS (ta.trend)
# ────────────────────────────────────────────────────────────────────────────

def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]; o = df["open"]; h = df["high"]; l = df["low"]

    # SMA & distance from SMA
    for n in SMA_WINDOWS:
        sma = ta.trend.sma_indicator(c, n)
        df[f"sma_{n}"]     = sma
        df[f"close_vs_sma_{n}"] = (c - sma) / (sma + 1e-9)

    # EMA
    for n in EMA_WINDOWS:
        df[f"ema_{n}"] = ta.trend.ema_indicator(c, n)

    # MACD
    macd = ta.trend.MACD(c, MACD_FAST, MACD_SLOW, MACD_SIGNAL)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"]   = macd.macd_diff()

    # ADX
    adx = ta.trend.ADXIndicator(h, l, c, 14)
    df["adx"]    = adx.adx()
    df["adx_pos"] = adx.adx_pos()
    df["adx_neg"] = adx.adx_neg()

    # Parabolic SAR
    psar = ta.trend.PSARIndicator(h, l, c)
    df["psar"]      = psar.psar()
    df["psar_up"]   = psar.psar_up_indicator()
    df["psar_down"] = psar.psar_down_indicator()

    # Ichimoku
    ichi = ta.trend.IchimokuIndicator(h, l, 9, 26, 52)
    df["ichi_conv"]    = ichi.ichimoku_conversion_line()
    df["ichi_base"]    = ichi.ichimoku_base_line()
    df["ichi_a"]       = ichi.ichimoku_a()
    df["ichi_b"]       = ichi.ichimoku_b()

    # Mass Index
    df["mass_index"] = ta.trend.mass_index(h, l)

    # DPO
    df["dpo"] = ta.trend.dpo(c, 20)

    return df


# ────────────────────────────────────────────────────────────────────────────
# MOMENTUM INDICATORS (ta.momentum)
# ────────────────────────────────────────────────────────────────────────────

def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]; h = df["high"]; l = df["low"]

    # RSI
    df["rsi"] = ta.momentum.RSIIndicator(c, RSI_PERIOD).rsi()
    df["rsi_overbought"] = (df["rsi"] > 70).astype(float)
    df["rsi_oversold"]   = (df["rsi"] < 30).astype(float)

    # Stochastic
    stoch = ta.momentum.StochasticOscillator(h, l, c, STOCH_WINDOW, 3)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    # CCI
    df["cci"] = ta.momentum.CCIIndicator(h, l, c, CCI_WINDOW).cci()

    # Williams %R
    df["williams_r"] = ta.momentum.WilliamsRIndicator(h, l, c, WILLIAMS_WINDOW).williams_r()

    # ROC
    for n in ROC_WINDOWS:
        df[f"roc_{n}"] = ta.momentum.ROCIndicator(c, n).roc()

    # TSI
    df["tsi"] = ta.momentum.TSIIndicator(c).tsi()

    # Ultimate Oscillator
    df["ultimate_osc"] = ta.momentum.UltimateOscillator(h, l, c).ultimate_oscillator()

    # Awesome Oscillator
    df["awesome_osc"] = ta.momentum.AwesomeOscillatorIndicator(h, l).awesome_oscillator()

    # KAMA
    df["kama"] = ta.momentum.KAMAIndicator(c).kama()
    df["close_vs_kama"] = (c - df["kama"]) / (df["kama"] + 1e-9)

    return df


# ────────────────────────────────────────────────────────────────────────────
# VOLATILITY INDICATORS (ta.volatility)
# ────────────────────────────────────────────────────────────────────────────

def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]; h = df["high"]; l = df["low"]; o = df["open"]

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(c, BB_WINDOW, BB_STD)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"]   = bb.bollinger_mavg()
    df["bb_pband"] = bb.bollinger_pband()   # %B ∈ [0,1]
    df["bb_wband"] = bb.bollinger_wband()   # bandwidth

    # ATR
    df["atr"]       = ta.volatility.AverageTrueRange(h, l, c, ATR_PERIOD).average_true_range()
    df["atr_normed"] = df["atr"] / (c + 1e-9)  # ATR as % of price

    # Keltner Channel
    kc = ta.volatility.KeltnerChannel(h, l, c, 20)
    df["kc_upper"]  = kc.keltner_channel_hband()
    df["kc_lower"]  = kc.keltner_channel_lband()
    df["kc_pband"]  = kc.keltner_channel_pband()
    df["kc_wband"]  = kc.keltner_channel_wband()

    # Donchian Channel
    dc = ta.volatility.DonchianChannel(h, l, c, 20)
    df["dc_high"]  = dc.donchian_channel_hband()
    df["dc_low"]   = dc.donchian_channel_lband()
    df["dc_wband"] = dc.donchian_channel_wband()

    # Ulcer Index
    df["ulcer"]    = ta.volatility.UlcerIndex(c, 14).ulcer_index()

    # ── Manual Volatility Estimators ──────────────────────────────────────
    log_ret = np.log(c / c.shift(1))

    # Close-to-Close rolling σ
    for n in VOL_WINDOWS:
        df[f"vol_{n}"] = log_ret.rolling(n).std()

    # Parkinson estimator: sqrt(1/(4n·ln2) · Σ[ln(H/L)]²)
    log_hl = np.log(h / l).clip(lower=1e-9)
    for n in VOL_WINDOWS:
        df[f"parkinson_{n}"] = np.sqrt(
            (log_hl**2).rolling(n).mean() / (4 * np.log(2))
        )

    # Garman-Klass estimator
    gk = 0.5 * (np.log(h / l).clip(1e-9))**2 - (2*np.log(2) - 1) * (np.log(c / o).clip(-5,5))**2
    for n in VOL_WINDOWS:
        df[f"garman_klass_{n}"] = np.sqrt(gk.rolling(n).mean().clip(lower=0))

    return df


# ────────────────────────────────────────────────────────────────────────────
# VOLUME INDICATORS (ta.volume)
# ────────────────────────────────────────────────────────────────────────────

def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]; h = df["high"]; l = df["low"]; v = df["volume"]; o = df["open"]

    # OBV
    obv = ta.volume.OnBalanceVolumeIndicator(c, v)
    df["obv"]     = obv.on_balance_volume()
    df["obv_roc"] = df["obv"].pct_change(10)   # 10-day OBV rate of change

    # MFI
    df["mfi"] = ta.volume.MFIIndicator(h, l, c, v, 14).money_flow_index()

    # CMF
    df["cmf"] = ta.volume.ChaikinMoneyFlowIndicator(h, l, c, v, 20).chaikin_money_flow()

    # EMV
    df["emv"]      = ta.volume.EaseOfMovementIndicator(h, l, v, 14).ease_of_movement()
    df["emv_signal"] = ta.volume.EaseOfMovementIndicator(h, l, v, 14).sma_ease_of_movement()

    # Force Index
    df["force_index"] = ta.volume.ForceIndexIndicator(c, v, 13).force_index()

    # Volume Pressure Ratio
    df["vpt"]   = ta.volume.VolumePriceTrendIndicator(c, v).volume_price_trend()

    # Relative volume: today vs 20-day average
    df["rel_vol"] = v / (v.rolling(20).mean() + 1)

    # Volume change lags
    for k in VOL_LAG_STEPS:
        df[f"vol_lag_{k}"] = v.pct_change(k)

    return df


# ────────────────────────────────────────────────────────────────────────────
# CANDLESTICK STRUCTURAL COMPONENTS (custom)
# ────────────────────────────────────────────────────────────────────────────

def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    o = df["open"]; h = df["high"]; l = df["low"]; c = df["close"]

    df["candle_body"]         = np.abs(c - o)
    df["candle_upper_shadow"] = h - np.maximum(o, c)
    df["candle_lower_shadow"] = np.minimum(o, c) - l
    df["candle_range"]        = (h - l).clip(lower=1e-6)
    df["body_to_range"]       = df["candle_body"] / df["candle_range"]
    df["upper_shadow_ratio"]  = df["candle_upper_shadow"] / df["candle_range"]
    df["lower_shadow_ratio"]  = df["candle_lower_shadow"] / df["candle_range"]
    df["shadow_asymmetry"]    = (df["candle_upper_shadow"] - df["candle_lower_shadow"]) / df["candle_range"]
    df["candle_dir"]          = np.sign(c - o)   # +1 bullish, -1 bearish
    df["intraday_return"]     = (c - o) / (o + 1e-9)
    df["overnight_gap"]       = np.log((o / c.shift(1)).clip(lower=1e-9))

    return df


# ────────────────────────────────────────────────────────────────────────────
# LAG RETURN FEATURES (custom)
# ────────────────────────────────────────────────────────────────────────────

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    log_ret = np.log(c / c.shift(1))

    for k in LAG_RETURNS:
        df[f"ret_lag_{k}"]  = log_ret.shift(k)
        df[f"dir_lag_{k}"]  = np.sign(df[f"ret_lag_{k}"])

    df["cum_ret_5"]  = np.log(c / c.shift(5))
    df["cum_ret_10"] = np.log(c / c.shift(10))
    df["cum_ret_20"] = np.log(c / c.shift(20))

    return df


# ────────────────────────────────────────────────────────────────────────────
# MARKET REGIME FEATURES (custom)
# ────────────────────────────────────────────────────────────────────────────

def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]; v = df["volume"]

    # 52-week High/Low position
    H252 = c.rolling(252, min_periods=60).max()
    L252 = c.rolling(252, min_periods=60).min()
    df["pos_52w"] = (c - L252) / (H252 - L252 + 1e-9)

    # Trend direction
    sma5  = c.rolling(5).mean()
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    df["trend_dir"]  = np.sign(sma5 - sma20)
    df["trend_dir2"] = np.sign(sma20 - sma50)

    # Volume trend
    df["vol_trend"]      = v.rolling(5).mean() / (v.rolling(20).mean() + 1)
    df["vol_trend_dir"]  = np.sign(df["vol_trend"] - 1)

    # Volatility regime
    log_ret = np.log(c / c.shift(1))
    df["vol_regime"] = log_ret.rolling(5).std() / (log_ret.rolling(20).std() + 1e-9)

    # GARCH(1,1) conditional volatility (simplified rolling EWMA approx for speed)
    # Full GARCH fitted in statistical models phase; here we use EWMA proxy
    sq_ret = log_ret**2
    df["garch_vol"] = np.sqrt(sq_ret.ewm(span=20, adjust=False).mean())

    return df


# ────────────────────────────────────────────────────────────────────────────
# MASTER FEATURE ENGINEERING FUNCTION
# ────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """
    Run full feature engineering pipeline on cleaned OHLCV DataFrame.
    Returns df with 80+ feature columns.
    """
    if not TA_AVAILABLE:
        raise RuntimeError("Install ta library: pip install ta")

    df = df.copy()

    df = add_trend_features(df)
    df = add_momentum_features(df)
    df = add_volatility_features(df)
    df = add_volume_features(df)
    df = add_candle_features(df)
    df = add_lag_features(df)
    df = add_regime_features(df)

    # Add targets
    from data.preprocessing import add_targets
    df = add_targets(df)

    # Drop rows with NaN (warm-up period)
    df = df.dropna(subset=["rsi","macd","sma_200","ret_lag_1"])

    n_feat = sum(1 for c in df.columns if c not in
                 ["open","high","low","close","volume","log_return","target_reg","target_cls"])
    if ticker:
        print(f"  ✔ {ticker}: {len(df):,} rows × {n_feat} features")

    return df


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return list of all engineered feature column names (excluding OHLCV and targets)."""
    exclude = {"open","high","low","close","volume","log_return","target_reg","target_cls"}
    return [c for c in df.columns if c not in exclude]


def engineer_all(cleaned_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Apply engineer_features to all tickers. Returns dict of feature DataFrames."""
    from typing import Dict
    result = {}
    print(f"\n{'='*60}")
    print(f"PHASE 3 · Feature Engineering (ta library)")
    print(f"{'='*60}")
    for ticker, df in cleaned_data.items():
        try:
            result[ticker] = engineer_features(df, ticker)
        except Exception as e:
            print(f"  ✗ {ticker}: {e}")
    print(f"\n  ✔ Engineered: {len(result)} tickers")
    return result
