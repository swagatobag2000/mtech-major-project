"""
explainability/shap_explainer.py — DeepSHAP + TreeSHAP wrapper
risk/quantification.py — VaR, CVaR, GARCH, composite risk score
fusion/decision_engine.py — FullFusionDecisionEngine
"""

import numpy as np
import pandas as pd
import torch
import warnings; warnings.filterwarnings("ignore")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *

# ══════════════════════════════════════════════════════════════════════════════
# EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════

class SHAPExplainer:
    """
    Unified SHAP wrapper: TreeSHAP for ML, DeepSHAP for DL models.
    Outputs 5-signal SHAPFusionAdapter vector per prediction.
    """
    def __init__(self, model_type: str = "tree"):
        self.model_type = model_type  # "tree" | "deep"
        self.explainer  = None

    def fit_tree(self, model, X_background: np.ndarray):
        """Fit TreeSHAP explainer."""
        import shap
        self.explainer = shap.TreeExplainer(model)
        print("  ✔ TreeSHAP explainer fitted")

    def fit_deep(self, model, X_background: np.ndarray):
        """Fit DeepSHAP explainer using M=100 background samples."""
        import shap
        bg = torch.FloatTensor(X_background[:100])
        self.explainer = shap.DeepExplainer(model, bg)
        print("  ✔ DeepSHAP explainer fitted (100 background samples)")

    def shap_values(self, X: np.ndarray) -> np.ndarray:
        """Returns per-feature SHAP values array."""
        if self.explainer is None:
            raise RuntimeError("Call fit_tree() or fit_deep() first")
        vals = self.explainer.shap_values(X)
        if isinstance(vals, list):
            vals = vals[1]  # class 1 for binary
        return np.array(vals)   # (N, L*F) or (N, L, F)

    def fusion_signals(self, shap_vals: np.ndarray, feature_names: list = None) -> dict:
        """
        Convert SHAP vector to 5-signal SHAPFusionAdapter dict.
        shap_vals: 1-D array (N_features,)
        """
        if shap_vals.ndim > 1:
            shap_flat = shap_vals.mean(axis=0)
        else:
            shap_flat = shap_vals

        pos_vals = shap_flat[shap_flat > 0]
        neg_vals = shap_flat[shap_flat < 0]

        bull_score = float(pos_vals.sum()) if len(pos_vals) else 0.0
        bear_score = float(abs(neg_vals.sum())) if len(neg_vals) else 0.0
        total      = bull_score + bear_score + 1e-9
        confidence = min(max(abs(bull_score - bear_score) / total, 0.0), 1.0)
        direction  = 1 if bull_score >= bear_score else -1
        delta      = direction * confidence * SHAP_DELTA_SCALE

        return {
            "shap_bull_score":  bull_score,
            "shap_bear_score":  bear_score,
            "shap_confidence":  confidence,
            "shap_direction":   direction,
            "shap_delta":       delta,
        }

    def plot_summary(self, shap_vals, X, feature_names=None, max_display=20, title="SHAP Summary"):
        import shap, matplotlib.pyplot as plt
        if shap_vals.ndim == 3:
            sv = shap_vals.mean(axis=1)
        else:
            sv = shap_vals
        X2 = X.reshape(len(X), -1) if X.ndim == 3 else X
        plt.figure(figsize=(10, 6))
        shap.summary_plot(sv, X2, feature_names=feature_names,
                          max_display=max_display, show=False)
        plt.title(title)
        plt.tight_layout()
        return plt.gcf()


# ══════════════════════════════════════════════════════════════════════════════
# RISK QUANTIFICATION
# ══════════════════════════════════════════════════════════════════════════════

class RiskQuantifier:
    """
    Computes per-bar composite risk score R_t ∈ [0,1]:
    - Four volatility estimators (rolling)
    - Three VaR formulations (95%)
    - CVaR (Expected Shortfall)
    - GARCH(1,1) conditional volatility
    - Rolling MDD
    - High-risk regime flag
    """
    def __init__(self, window: int = RISK_VOL_WINDOW, conf: float = RISK_VAR_CONFIDENCE):
        self.window = window
        self.conf   = conf

    def compute(self, close: pd.Series) -> pd.DataFrame:
        """
        Input: close price series.
        Returns DataFrame with all risk metrics aligned to close.index.
        """
        ret = np.log(close / close.shift(1))
        df  = pd.DataFrame(index=close.index)

        # ── Volatility estimators
        df["vol_cc"]     = ret.rolling(self.window).std()
        df["vol_20"]     = ret.rolling(20).std()
        df["vol_60"]     = ret.rolling(60).std()
        df["garch_ewma"] = np.sqrt((ret**2).ewm(span=20, adjust=False).mean())

        # ── Rolling quantile-based VaR
        alpha = 1.0 - self.conf   # 0.05
        df["var_hist"] = ret.rolling(self.window*5).quantile(alpha)

        # ── Parametric VaR (assumes normality)
        from scipy.stats import norm
        df["var_param"] = df["vol_cc"] * norm.ppf(alpha)

        # ── Cornish-Fisher VaR
        skew = ret.rolling(self.window*5).skew()
        kurt = ret.rolling(self.window*5).kurt()
        z    = norm.ppf(alpha)
        z_cf = (z + (z**2 - 1)*skew/6 + (z**3 - 3*z)*kurt/24 - (2*z**3 - 5*z)*skew**2/36)
        df["var_cf"] = df["vol_cc"] * z_cf

        # ── CVaR (Expected Shortfall): mean of worst alpha fraction
        def cvar_rolling(series, w, a):
            result = np.full(len(series), np.nan)
            arr    = series.values
            for i in range(w, len(arr)):
                window = arr[max(0,i-w*5):i]
                cutoff = np.nanquantile(window, a)
                below  = window[window <= cutoff]
                result[i] = below.mean() if len(below) else cutoff
            return result
        df["cvar"] = cvar_rolling(ret, self.window, alpha)

        # ── Rolling MDD (trailing 252 days)
        cum = (1 + ret).cumprod()
        peak = cum.rolling(252, min_periods=1).max()
        df["mdd_rolling"] = (peak - cum) / (peak + 1e-9)

        # ── Composite risk score: R_t ∈ [0,1] — equal weights, normalised by rolling max
        def norm_col(s):
            rm = s.rolling(252, min_periods=20).max().abs()
            return (s.abs() / (rm + 1e-9)).clip(0, 1)

        df["R_t"] = (norm_col(df["vol_cc"]) +
                     norm_col(df["var_hist"].abs()) +
                     norm_col(df["cvar"].abs())) / 3.0

        # ── High-risk regime flag
        p80 = df["vol_cc"].rolling(252, min_periods=60).quantile(RISK_HIGH_VOL_PCTILE/100)
        df["high_risk"] = (df["vol_cc"] > p80).astype(float)

        return df.fillna(method="bfill").fillna(0)

    def add_to_feature_df(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        """Compute risk metrics and merge into feature DataFrame."""
        risk_df = self.compute(feat_df["close"])
        for col in risk_df.columns:
            feat_df[f"risk_{col}"] = risk_df[col].values
        return feat_df


# ══════════════════════════════════════════════════════════════════════════════
# FUSION DECISION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class FullFusionDecisionEngine:
    """
    Integrates nine signal streams into a single fusion score S_t.

    S_t = (2*p_t - 1) * α_t * (1 - R_t) + δ * A_t

    Signals:
      p_t        — DL forecast probability
      α_t        — Pattern strength (from PFE)
      R_t        — Composite risk score
      P_t        — Pattern signal (-1/0/+1)
      pfe_*      — Multi-timeframe pattern embedding
      shap_*     — SHAP fusion adapter signals
      attn_*     — Attention weight entropy (temporal importance)
    """

    def __init__(self,
                 tau1: float = FUSION_TAU1_DEFAULT,
                 tau2: float = FUSION_TAU2_DEFAULT,
                 tau1_hr: float = FUSION_TAU1_HIGH_RISK,
                 tau2_hr: float = FUSION_TAU2_HIGH_RISK):
        self.tau1    = tau1
        self.tau2    = tau2
        self.tau1_hr = tau1_hr
        self.tau2_hr = tau2_hr

    def compute_signal(
        self,
        p_t:              float,         # DL forecast probability [0,1]
        R_t:              float,         # composite risk score [0,1]
        pattern_signal:   float = 0.0,   # P_t ∈ {-1,0,+1}
        pattern_strength: float = 0.5,   # α_t ∈ [0,1]
        pfe_agg:          float = 0.0,   # pattern feature encoder aggregate
        pfe_consistency:  float = 0.5,
        shap_delta:       float = 0.0,
        shap_direction:   int   = 0,
        shap_confidence:  float = 0.5,
        high_risk:        int   = 0,
    ) -> dict:
        # ── Step 1: refinements before fusion
        # PFE adjustment
        p_adj = np.clip(p_t + pfe_agg * pfe_consistency * PFE_ADJ_SCALE, 0, 1)

        # SHAP alignment check
        pred_dir = 1 if p_adj > 0.5 else -1
        A_t      = int(pred_dir == shap_direction and pattern_signal != 0) * pred_dir

        # ── Step 2: multiplicative fusion score
        S_t = (2 * p_adj - 1) * pattern_strength * (1 - R_t) + shap_delta * A_t

        # ── Step 3: additive sanity check (override SHAP if conflict)
        additive_S = (FUSION_W1 * (2*p_adj - 1) +
                      FUSION_W2 * (pattern_signal * pattern_strength) -
                      FUSION_W3 * R_t)
        # Blend: 70% multiplicative, 30% additive
        S_t = 0.7 * S_t + 0.3 * additive_S

        # ── Step 4: threshold (tighten in high-risk regime)
        tau1 = self.tau1_hr if high_risk else self.tau1
        tau2 = self.tau2_hr if high_risk else self.tau2

        if   S_t > tau1: decision = "BUY"
        elif S_t < tau2: decision = "SELL"
        else:            decision = "HOLD"

        return {
            "S_t":          round(float(S_t), 6),
            "p_t":          round(float(p_adj), 6),
            "R_t":          round(float(R_t), 6),
            "A_t":          int(A_t),
            "alpha_t":      round(float(pattern_strength), 6),
            "pattern":      int(pattern_signal),
            "decision":     decision,
            "high_risk":    int(high_risk),
            "tau1":         tau1,
            "tau2":         tau2,
        }

    def run_on_test(
        self,
        probs:    np.ndarray,
        risk_df:  pd.DataFrame,
        feat_df:  pd.DataFrame,
        dates:    pd.DatetimeIndex,
        shap_signals: list = None,
    ) -> pd.DataFrame:
        """
        Apply fusion engine to full test set.
        Returns DataFrame with all signal columns + decisions.
        """
        records = []
        for i, date in enumerate(dates):
            idx = feat_df.index.get_indexer([date], method="nearest")[0]
            if idx < 0 or idx >= len(feat_df): continue

            row       = feat_df.iloc[idx]
            risk_row  = risk_df.iloc[min(idx, len(risk_df)-1)] if risk_df is not None else {}

            p_t    = float(probs[i])
            R_t    = float(risk_row.get("R_t", 0.3)) if isinstance(risk_row, pd.Series) else 0.3
            hr     = int(risk_row.get("high_risk", 0)) if isinstance(risk_row, pd.Series) else 0
            pat_s  = float(row.get("pattern_signal", 0))
            pat_st = float(row.get("pattern_strength", 0.5))
            pfe_a  = float(row.get("pfe_agg_signal", 0))
            pfe_c  = float(row.get("pfe_consistency", 0.5))

            shap   = shap_signals[i] if shap_signals and i < len(shap_signals) else {}
            s_delta = shap.get("shap_delta", 0.0)
            s_dir   = shap.get("shap_direction", 0)
            s_conf  = shap.get("shap_confidence", 0.5)

            result = self.compute_signal(
                p_t, R_t, pat_s, pat_st, pfe_a, pfe_c,
                s_delta, s_dir, s_conf, hr
            )
            result["date"] = date
            result["true_label"] = int(feat_df.iloc[idx].get("target_cls", -1))
            records.append(result)

        return pd.DataFrame(records).set_index("date") if records else pd.DataFrame()

    def calibrate_thresholds(
        self,
        probs_val: np.ndarray,
        feat_val:  pd.DataFrame,
        risk_val:  pd.DataFrame,
        dates_val: pd.DatetimeIndex,
        close_series: pd.Series,
    ) -> tuple:
        """
        Grid search over τ₁, τ₂ on validation set.
        Returns best (τ₁, τ₂) maximising Sharpe ratio.
        """
        from evaluation.metrics import BacktestEngine
        best_sharpe, best_tau1, best_tau2 = -np.inf, self.tau1, self.tau2

        for t1 in np.arange(0.05, 0.36, 0.05):
            for t2 in np.arange(-0.35, -0.04, 0.05):
                self.tau1, self.tau2 = round(t1,2), round(t2,2)
                dec_df = self.run_on_test(probs_val, risk_val, feat_val, dates_val)
                if dec_df.empty: continue
                bt = BacktestEngine(INITIAL_CAPITAL, TRANSACTION_COST, SLIPPAGE)
                perf = bt.run(dec_df, close_series)
                if perf["n_trades"] >= 20 and perf["sharpe"] > best_sharpe:
                    best_sharpe = perf["sharpe"]
                    best_tau1, best_tau2 = self.tau1, self.tau2

        self.tau1, self.tau2 = best_tau1, best_tau2
        print(f"  ✔ Calibrated thresholds: τ₁={best_tau1:.2f}  τ₂={best_tau2:.2f}  "
              f"Val Sharpe={best_sharpe:.4f}")
        return best_tau1, best_tau2

    def explain_decision(self, decision_row: dict, feature_row: pd.Series = None) -> str:
        """Generate natural-language explanation for a single decision."""
        d     = decision_row
        lines = [
            f"Decision: {d.get('decision','?')}  |  Score S_t = {d.get('S_t',0):.4f}",
            f"  Forecast prob p_t     = {d.get('p_t',0):.4f}  "
            f"({'Bullish' if d.get('p_t',0.5)>0.5 else 'Bearish'})",
            f"  Pattern signal P_t    = {'+1 (Bullish)' if d.get('pattern',0)==1 else ('-1 (Bearish)' if d.get('pattern',0)==-1 else '0 (Neutral)')}",
            f"  Pattern strength α_t  = {d.get('alpha_t',0):.4f}",
            f"  Risk score R_t        = {d.get('R_t',0):.4f}  "
            f"({'HIGH RISK — tightened thresholds' if d.get('high_risk') else 'Normal regime'})",
            f"  SHAP alignment A_t    = {d.get('A_t',0)}  "
            f"({'All signals agree' if abs(d.get('A_t',0))==1 else 'Mixed signals'})",
            f"  Thresholds: τ₁={d.get('tau1',0.15):.3f} / τ₂={d.get('tau2',-0.15):.3f}",
        ]
        return "\n".join(lines)
