"""
features/selection.py — Ensemble Voting Feature Selection
features/candlestick_patterns.py — 15 patterns + PatternFeatureEncoder
"""

# ══════════════════════════════════════════════════════════════════════════════
# SELECTION
# ══════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from xgboost import XGBClassifier
import warnings; warnings.filterwarnings("ignore")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *


def guaranteed_pattern_features() -> list:
    """19 pattern-derived features ALWAYS included regardless of voting."""
    structural = [
        "candle_body","candle_upper_shadow","candle_lower_shadow","candle_range",
        "body_to_range","upper_shadow_ratio","lower_shadow_ratio",
        "shadow_asymmetry","candle_dir",
    ]
    encoder = [
        "pattern_signal","pattern_strength",
        "pfe_agg_signal","pfe_bull_str","pfe_bear_str","pfe_pat_count",
        "pfe_max_str","pfe_consistency","pfe_body_ratio","pfe_trend_align",
    ]
    return structural + encoder


def select_features(
    train_df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "target_cls",
    verbose: bool = True,
) -> list:
    """
    Ensemble voting feature selection:
      Stage 1: Variance filter + Pearson correlation filter
      Stage 2: RF importance | XGBoost gain | Mutual Information
      Stage 3: Ensemble vote (≥ MIN_VOTES → retained)
      Override: guaranteed_pattern_features() always included
    """
    print(f"\n  Feature Selection: starting with {len(feature_cols)} features")

    X = train_df[feature_cols].fillna(0)
    y = train_df[target_col].fillna(0).astype(int)

    # ── Pre-filter 1: Variance Threshold
    vt = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    vt.fit(X)
    vt_mask = vt.get_support()
    cols_after_var = [c for c, m in zip(feature_cols, vt_mask) if m]
    if verbose:
        print(f"  Pre-filter 1 (Variance): {len(cols_after_var)} remain")

    # ── Pre-filter 2: Pearson Correlation
    X_vt  = train_df[cols_after_var].fillna(0)
    corr  = X_vt.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop  = [col for col in upper.columns if any(upper[col] > CORR_THRESHOLD)]
    cols_after_corr = [c for c in cols_after_var if c not in drop]
    if verbose:
        print(f"  Pre-filter 2 (Correlation): {len(cols_after_corr)} remain")

    X_sel = train_df[cols_after_corr].fillna(0)

    # ── Selector 1: Random Forest Importance
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED,
                                 n_jobs=-1, max_depth=8)
    rf.fit(X_sel, y)
    rf_imp = pd.Series(rf.feature_importances_, index=cols_after_corr).sort_values(ascending=False)
    cumsum = rf_imp.cumsum()
    rf_top = set(cumsum[cumsum <= 0.95].index.tolist() + [cumsum.index[0]])
    rf_top = set(list(rf_imp.index[:TOP_K_SELECTORS]))

    # ── Selector 2: XGBoost Gain
    xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         random_state=RANDOM_SEED, eval_metric="logloss",
                         verbosity=0, use_label_encoder=False)
    xgb.fit(X_sel, y)
    xgb_gain = pd.Series(xgb.get_booster().get_score(importance_type="gain"),
                          dtype=float).sort_values(ascending=False)
    xgb_top  = set(xgb_gain.index[:TOP_K_SELECTORS])

    # ── Selector 3: Mutual Information
    mi_scores = mutual_info_classif(X_sel, y, random_state=RANDOM_SEED)
    mi_series  = pd.Series(mi_scores, index=cols_after_corr).sort_values(ascending=False)
    mi_top     = set(mi_series.index[:TOP_K_SELECTORS])

    # ── Aggregate votes
    votes = {c: 0 for c in cols_after_corr}
    for c in rf_top:  votes[c] = votes.get(c,0) + 1
    for c in xgb_top: votes[c] = votes.get(c,0) + 1
    for c in mi_top:  votes[c] = votes.get(c,0) + 1

    selected = [c for c,v in votes.items() if v >= MIN_VOTES]

    # ── Override: always include guaranteed pattern features
    guaranteed = [c for c in guaranteed_pattern_features() if c in cols_after_corr]
    selected   = list(set(selected + guaranteed))

    if verbose:
        print(f"  ✔ Final selected: {len(selected)} features (including {len(guaranteed)} guaranteed)")

    return selected, {
        "votes": votes, "rf_top": list(rf_top),
        "xgb_top": list(xgb_top), "mi_top": list(mi_top),
        "rf_importances": rf_imp.to_dict(),
        "mi_scores": mi_series.to_dict(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# CANDLESTICK PATTERNS
# ══════════════════════════════════════════════════════════════════════════════

class PatternDetector:
    """Rule-based detection of 15 classical candlestick patterns."""

    @staticmethod
    def _body(o,c):   return abs(c - o)
    @staticmethod
    def _us(o,h,c):   return h - max(o,c)
    @staticmethod
    def _ls(o,l,c):   return min(o,c) - l
    @staticmethod
    def _range(h,l):  return max(h - l, 1e-9)

    def detect_row(self, row: pd.Series, trend: int) -> tuple:
        """
        Returns (signal, strength) for a single OHLCV row.
        signal: +1 (bullish), -1 (bearish), 0 (neutral)
        strength: α ∈ [0,1]
        trend: +1 (uptrend), -1 (downtrend)
        """
        o,h,l,c = row.get("open",0), row.get("high",0), row.get("low",0), row.get("close",0)
        body  = self._body(o,c)
        us    = self._us(o,h,c)
        ls    = self._ls(o,l,c)
        rng   = self._range(h,l)
        btr   = body / rng
        usr   = us / rng
        lsr   = ls / rng
        bull  = c > o

        # ── Single-candle ──
        # Doji
        if btr < PATTERN_DOJI_BODY_RATIO:
            return 0, 0.0
        # Bullish Marubozu
        if bull and btr > PATTERN_MARUBOZU_BODY_RATIO:
            return 1, btr
        # Bearish Marubozu
        if not bull and btr > PATTERN_MARUBOZU_BODY_RATIO:
            return -1, btr
        # Hammer (needs downtrend)
        if (ls > PATTERN_HAMMER_SHADOW_RATIO * body and
                us < 0.3 * body and bull and trend == -1):
            return 1, lsr
        # Inverted Hammer (needs downtrend)
        if (us > PATTERN_HAMMER_SHADOW_RATIO * body and
                ls < 0.3 * body and bull and trend == -1):
            return 1, usr
        # Shooting Star (needs uptrend)
        if (us > PATTERN_HAMMER_SHADOW_RATIO * body and
                ls < 0.3 * body and not bull and trend == 1):
            return -1, usr
        # Hanging Man (needs uptrend)
        if (ls > PATTERN_HAMMER_SHADOW_RATIO * body and
                us < 0.3 * body and btr < PATTERN_SMALL_BODY_RATIO and trend == 1):
            return -1, lsr
        # Spinning Top
        if btr < PATTERN_SMALL_BODY_RATIO and abs(usr - lsr) < 0.15:
            return 0, 0.0

        return 0, 0.0   # No named single-candle pattern

    def detect_multi(self, df: pd.DataFrame, i: int) -> tuple:
        """
        Detect multi-candle patterns at position i.
        Returns (signal, strength).
        """
        if i < 2:
            return 0, 0.0

        r0 = df.iloc[i];   r1 = df.iloc[i-1];   r2 = df.iloc[i-2]
        o0,h0,l0,c0 = r0["open"],r0["high"],r0["low"],r0["close"]
        o1,h1,l1,c1 = r1["open"],r1["high"],r1["low"],r1["close"]
        o2,h2,l2,c2 = r2["open"],r2["high"],r2["low"],r2["close"]

        body0 = abs(c0-o0); body1 = abs(c1-o1)
        rng0  = max(h0-l0,1e-9); rng1 = max(h1-l1,1e-9)
        bull0 = c0 > o0; bull1 = c1 > o1; bull2 = c2 > o2

        # ── 2-candle ──
        # Bullish Engulfing
        if (not bull1 and bull0 and c0 > o1 and o0 < c1 and body0 > body1):
            return 1, body0/rng0
        # Bearish Engulfing
        if (bull1 and not bull0 and c0 < o1 and o0 > c1 and body0 > body1):
            return -1, body0/rng0
        # Piercing Line
        if (not bull1 and bull0 and o0 < l1 and c0 > (c1 + (o1-c1)*0.5)):
            return 1, body0/rng0
        # Dark Cloud Cover
        if (bull1 and not bull0 and o0 > h1 and c0 < (c1 - (c1-o1)*0.5)):
            return -1, body0/rng0

        # ── 3-candle ──
        if i < 2:
            return 0, 0.0
        body2 = abs(c2-o2); rng2 = max(h2-l2,1e-9)
        # Morning Star
        if (not bull2 and body2/rng2 > 0.5 and   # large bear
                abs(c1-o1)/max(h1-l1,1e-9) < 0.3 and  # small body
                bull0 and c0 > (c2 + (o2-c2)*0.5)):
            return 1, body0/rng0
        # Evening Star
        if (bull2 and body2/rng2 > 0.5 and
                abs(c1-o1)/max(h1-l1,1e-9) < 0.3 and
                not bull0 and c0 < (c2 - (c2-o2)*0.5)):
            return -1, body0/rng0
        # Three White Soldiers
        if (bull0 and bull1 and bull2 and
                c0 > c1 > c2 and
                body0/rng0 > 0.6 and body1/rng1 > 0.6 and body2/rng2 > 0.6):
            return 1, body0/rng0
        # Three Black Crows
        if (not bull0 and not bull1 and not bull2 and
                c0 < c1 < c2 and
                body0/rng0 > 0.6 and body1/rng1 > 0.6 and body2/rng2 > 0.6):
            return -1, body0/rng0

        return 0, 0.0


class PatternFeatureEncoder:
    """
    Converts per-row pattern detection into dense 8-dim embedding vector.
    Applied per timeframe; 5 timeframes × 8 dims = 40-dim total.
    """
    COLS = ["pfe_agg_signal","pfe_bull_str","pfe_bear_str","pfe_pat_count",
            "pfe_max_str","pfe_consistency","pfe_body_ratio","pfe_trend_align"]

    def encode(self, df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
        """Add pattern_signal, pattern_strength, and all 8 pfe_* columns to df."""
        df = df.copy()
        detector = PatternDetector()
        signals, strengths = [], []

        # Compute trend for each row
        sma5  = df["close"].rolling(5).mean()
        sma20 = df["close"].rolling(20).mean()
        trend = np.sign(sma5 - sma20).fillna(0).astype(int)

        for i in range(len(df)):
            row = df.iloc[i]
            # Single-candle first
            sig, str_ = detector.detect_row(row, trend.iloc[i])
            if sig == 0:
                # Try multi-candle
                sig, str_ = detector.detect_multi(df, i)
            # Trend context filter: downweight reversal in wrong trend
            if sig == 1 and trend.iloc[i] == 1:
                str_ *= 0.3
            if sig == -1 and trend.iloc[i] == -1:
                str_ *= 0.3
            signals.append(sig)
            strengths.append(str_)

        df["pattern_signal"]   = signals
        df["pattern_strength"] = strengths

        # Build 8-dim embedding over a rolling window of recent patterns
        WIN = 5   # look at last 5 bars of pattern history
        agg, bull_s, bear_s, cnt, mx, cons, body, tal = [], [], [], [], [], [], [], []

        for i in range(len(df)):
            start = max(0, i - WIN + 1)
            sigs  = df["pattern_signal"].iloc[start:i+1].values
            strs  = df["pattern_strength"].iloc[start:i+1].values

            bull_fired = [(s,st) for s,st in zip(sigs,strs) if s == 1]
            bear_fired = [(s,st) for s,st in zip(sigs,strs) if s == -1]
            all_fired  = [st for s,st in zip(sigs,strs) if s != 0]

            n_fired = len(all_fired)
            n_total = WIN

            _bull  = sum(st for _,st in bull_fired)
            _bear  = sum(st for _,st in bear_fired)
            _agg   = np.clip((_bull - _bear) / (n_total + 1e-9), -1, 1)
            _cnt   = n_fired / n_total
            _mx    = max(all_fired) if all_fired else 0.0
            _sign  = +1 if _agg >= 0 else -1
            _cons  = (sum(1 for s,_ in zip(sigs,strs) if (s==1 and _sign==1) or (s==-1 and _sign==-1))
                      / max(n_fired,1)) if n_fired > 0 else 0.0
            _body  = df["body_to_range"].iloc[i] if "body_to_range" in df.columns else 0.5
            _tal   = float(np.sign(_agg) == trend.iloc[i]) if _agg != 0 else 0.5

            agg.append(_agg); bull_s.append(_bull); bear_s.append(_bear)
            cnt.append(_cnt); mx.append(_mx); cons.append(_cons)
            body.append(_body); tal.append(_tal)

        df["pfe_agg_signal"]  = agg
        df["pfe_bull_str"]    = bull_s
        df["pfe_bear_str"]    = bear_s
        df["pfe_pat_count"]   = cnt
        df["pfe_max_str"]     = mx
        df["pfe_consistency"] = cons
        df["pfe_body_ratio"]  = body
        df["pfe_trend_align"] = tal

        if verbose:
            n_bullish = sum(1 for s in signals if s == 1)
            n_bearish = sum(1 for s in signals if s == -1)
            print(f"  Patterns: {n_bullish} bullish, {n_bearish} bearish, "
                  f"{len(signals)-n_bullish-n_bearish} neutral")
        return df


def add_patterns_to_all(feat_data: dict, verbose: bool = True) -> dict:
    """Apply PatternFeatureEncoder to all tickers."""
    encoder = PatternFeatureEncoder()
    result  = {}
    print(f"\n  Encoding candlestick patterns for {len(feat_data)} tickers ...")
    for ticker, df in feat_data.items():
        try:
            result[ticker] = encoder.encode(df, verbose=False)
        except Exception as e:
            print(f"  ✗ {ticker}: {e}")
            result[ticker] = df
    print(f"  ✔ Pattern encoding complete")
    return result
