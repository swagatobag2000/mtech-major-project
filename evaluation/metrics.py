"""
evaluation/metrics.py — Backtesting engine + all metrics + results recorder
"""

import numpy as np
import pandas as pd
import json
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *


# ─── CLASSIFICATION METRICS ──────────────────────────────────────────────────

def classification_metrics(y_true, y_pred_proba, threshold=0.5) -> dict:
    from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                                  recall_score, accuracy_score, confusion_matrix)
    y_pred = (y_pred_proba >= threshold).astype(int)
    try:
        auc = roc_auc_score(y_true, y_pred_proba)
    except Exception:
        auc = 0.5
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel() if len(np.unique(y_true))>1 else (0,0,0,0)
    return {
        "accuracy":   accuracy_score(y_true, y_pred),
        "auc_roc":    auc,
        "f1":         f1_score(y_true, y_pred, zero_division=0),
        "precision":  precision_score(y_true, y_pred, zero_division=0),
        "recall":     recall_score(y_true, y_pred, zero_division=0),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


# ─── BACKTEST ENGINE ─────────────────────────────────────────────────────────

class BacktestEngine:
    """
    Realistic backtesting with transaction costs, slippage, and benchmark comparison.
    Signal column expected: "decision" ∈ {BUY, SELL, HOLD}
    """
    def __init__(self, capital=INITIAL_CAPITAL,
                 txn_cost=TRANSACTION_COST, slippage=SLIPPAGE):
        self.capital   = capital
        self.txn_cost  = txn_cost
        self.slippage  = slippage

    def run(self, decision_df: pd.DataFrame, close: pd.Series) -> dict:
        """
        decision_df: index=dates, must have column 'decision' (BUY/SELL/HOLD)
                     may also have 'S_t', 'p_t', 'R_t'
        close:       daily close price series (same ticker, full history)
        Returns performance dict.
        """
        dates = decision_df.index
        close = close.reindex(dates, method="nearest").fillna(method="ffill")

        equity   = self.capital
        position = 0   # shares held
        entry_price = 0
        equity_curve, returns, trades = [equity], [], []
        n_pos = n_neg = 0

        for i, date in enumerate(dates):
            if i == 0: continue
            dec   = decision_df["decision"].iloc[i-1]
            price = close.iloc[i] * (1 + self.slippage)  # execution at open t+1

            # Execute signal
            if dec == "BUY" and position == 0:
                cost        = equity * (self.txn_cost)
                shares      = (equity - cost) / price
                position    = shares
                entry_price = price
                equity     -= equity   # all in

            elif dec == "SELL" and position > 0:
                proceeds    = position * price * (1 - self.txn_cost)
                ret         = (price - entry_price) / entry_price
                trades.append(ret)
                n_pos += int(ret > 0); n_neg += int(ret <= 0)
                equity      = proceeds
                position    = 0

            # MTM equity
            if position > 0:
                curr_equity = position * close.iloc[i]
            else:
                curr_equity = equity
            equity_curve.append(curr_equity)

            if i > 0:
                prev = equity_curve[-2]
                returns.append((curr_equity - prev) / (prev + 1e-9))

        # Close open position at end
        if position > 0:
            final_price = close.iloc[-1] * (1 - self.txn_cost)
            equity = position * final_price
            equity_curve[-1] = equity

        returns = np.array(returns)
        equity_curve = np.array(equity_curve)

        return self._compute_metrics(equity_curve, returns, trades, close)

    def _compute_metrics(self, equity_curve, returns, trades, close) -> dict:
        ret_annual = (equity_curve[-1] / equity_curve[0]) ** (TRADING_DAYS_YEAR / max(len(returns), 1)) - 1
        rf_daily   = RISK_FREE_RATE_ANNUAL / TRADING_DAYS_YEAR

        mean_r  = np.mean(returns) if len(returns) else 0
        std_r   = np.std(returns) + 1e-9 if len(returns) else 1
        neg_r   = returns[returns < 0]
        std_dn  = np.std(neg_r) + 1e-9 if len(neg_r) else std_r

        sharpe  = np.sqrt(TRADING_DAYS_YEAR) * (mean_r - rf_daily) / std_r
        sortino = np.sqrt(TRADING_DAYS_YEAR) * (mean_r - rf_daily) / std_dn

        peak    = np.maximum.accumulate(equity_curve)
        dd      = (peak - equity_curve) / (peak + 1e-9)
        mdd     = float(dd.max())
        calmar  = ret_annual / (mdd + 1e-9)

        n_trades    = len(trades)
        win_rate    = sum(1 for t in trades if t > 0) / max(n_trades, 1)
        gross_pos   = sum(t for t in trades if t > 0)
        gross_neg   = abs(sum(t for t in trades if t < 0)) + 1e-9
        profit_fac  = gross_pos / gross_neg

        return {
            "final_equity":    round(equity_curve[-1], 2),
            "total_return":    round((equity_curve[-1]/equity_curve[0] - 1) * 100, 2),
            "annual_return":   round(ret_annual * 100, 2),
            "sharpe":          round(sharpe, 4),
            "sortino":         round(sortino, 4),
            "mdd":             round(mdd * 100, 2),
            "calmar":          round(calmar, 4),
            "win_rate":        round(win_rate * 100, 2),
            "profit_factor":   round(profit_fac, 4),
            "n_trades":        n_trades,
            "equity_curve":    equity_curve.tolist(),
        }

    def run_benchmark_bnh(self, close: pd.Series) -> dict:
        """Buy-and-hold benchmark."""
        ec   = close.values / close.values[0] * self.capital
        rets = np.diff(ec) / (ec[:-1] + 1e-9)
        return self._compute_metrics(ec, rets, [(ec[-1]-ec[0])/ec[0]], close)

    def run_benchmark_random(self, n_dates, close, n_sims=200) -> dict:
        """Random signal benchmark — Monte Carlo over n_sims runs."""
        results = []
        for _ in range(n_sims):
            dec = pd.DataFrame({
                "decision": np.random.choice(["BUY","HOLD","SELL"],
                             size=n_dates, p=[0.3,0.4,0.3])
            }, index=close.index[:n_dates])
            results.append(self.run(dec, close))
        metrics = {k: np.mean([r[k] for r in results if isinstance(r[k], float)])
                   for k in ["sharpe","sortino","mdd","annual_return","win_rate","profit_factor"]}
        metrics["n_trades"] = int(np.mean([r["n_trades"] for r in results]))
        return metrics


# ─── WALK-FORWARD VALIDATION ────────────────────────────────────────────────

def walk_forward_eval(probs_val, y_val, feat_val, close_val,
                       step=63, window=252) -> list:
    """
    Expanding-window walk-forward validation.
    step = 63 trading days (1 quarter).
    Returns list of per-window metrics.
    """
    results = []
    n = len(y_val)
    for start in range(0, n - step, step):
        end  = min(start + window, n)
        y_w  = y_val[start:end]
        p_w  = probs_val[start:end]
        m    = classification_metrics(y_w, p_w)
        m["window_start"] = start
        m["window_end"]   = end
        results.append(m)
    return results


# ─── DIEBOLD-MARIANO TEST ─────────────────────────────────────────────────────

def diebold_mariano_test(y_true, pred1, pred2, h=1) -> dict:
    """
    DM test: H0: equal predictive accuracy between pred1 and pred2.
    Uses squared loss.
    """
    e1 = (y_true - pred1)**2
    e2 = (y_true - pred2)**2
    d  = e1 - e2
    dm = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-9)
    from scipy import stats
    pval = 2 * stats.t.sf(abs(dm), df=len(d)-1)
    return {"dm_stat": round(float(dm),4), "p_value": round(float(pval),4),
            "significant_5pct": bool(pval < 0.05)}


# ─── RESULTS RECORDER (for Chapter 4 writing) ────────────────────────────────

class ResultsRecorder:
    """
    Phase-wise results recorder.
    Saves all model metrics to JSON + CSV for Chapter 4 / thesis writing.
    """
    def __init__(self, save_dir: Path = RESULTS_DIR):
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.records  = {}    # phase_name → list of result dicts

    def record(self, phase: str, model_name: str, ticker: str,
               train_metrics: dict, val_metrics: dict, test_metrics: dict,
               backtest: dict = None, params: dict = None, notes: str = ""):
        entry = {
            "phase":   phase,
            "model":   model_name,
            "ticker":  ticker,
            "train":   train_metrics,
            "val":     val_metrics,
            "test":    test_metrics,
            "backtest": backtest or {},
            "params":  params or {},
            "notes":   notes,
        }
        if phase not in self.records:
            self.records[phase] = []
        self.records[phase].append(entry)

    def save(self, filename: str = "all_results.json"):
        fpath = self.save_dir / filename
        with open(fpath, "w") as f:
            json.dump(self.records, f, indent=2, default=str)
        print(f"  ✔ Results saved → {fpath}")
        # Also save flat CSV for each phase
        for phase, entries in self.records.items():
            rows = []
            for e in entries:
                row = {"phase": e["phase"], "model": e["model"], "ticker": e["ticker"],
                       "notes": e["notes"]}
                for split in ["train","val","test"]:
                    for k,v in e.get(split,{}).items():
                        row[f"{split}_{k}"] = v
                for k,v in e.get("backtest",{}).items():
                    if not isinstance(v, list):
                        row[f"bt_{k}"] = v
                rows.append(row)
            if rows:
                pd.DataFrame(rows).to_csv(
                    self.save_dir / f"{phase.replace(' ','_')}_results.csv", index=False)

    def summary_table(self, phase: str = None) -> pd.DataFrame:
        """Return a formatted summary table for copy-paste into Chapter 4."""
        rows = []
        for ph, entries in self.records.items():
            if phase and ph != phase: continue
            for e in entries:
                rows.append({
                    "Phase":   ph,
                    "Model":   e["model"],
                    "Ticker":  e["ticker"],
                    "Val Acc": round(e["val"].get("accuracy",0)*100,2),
                    "Val AUC": round(e["val"].get("auc_roc",0),4),
                    "Val F1":  round(e["val"].get("f1",0),4),
                    "Test Acc":round(e["test"].get("accuracy",0)*100,2),
                    "Test AUC":round(e["test"].get("auc_roc",0),4),
                    "Sharpe":  round(e["backtest"].get("sharpe",0),4),
                    "MDD%":    round(e["backtest"].get("mdd",0),2),
                    "WinRate%":round(e["backtest"].get("win_rate",0),2),
                    "Trades":  e["backtest"].get("n_trades",0),
                })
        return pd.DataFrame(rows)

    def latex_table(self, phase: str = None) -> str:
        """Generate LaTeX tabular from summary for thesis appendix."""
        df = self.summary_table(phase)
        if df.empty: return ""
        return df.to_latex(index=False, float_format="%.4f",
                           caption=f"Results Summary — {phase or 'All Phases'}",
                           label=f"tab:results_{(phase or 'all').replace(' ','_').lower()}")


# ─── PLOTTING UTILITIES ──────────────────────────────────────────────────────

def plot_equity_curves(bt_results: dict, title: str = "Equity Curves",
                        save_path: Path = None):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.rcParams.update({"figure.dpi": 120, "font.size": 11})

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    colors = {"Fusion Model":"#00c8ff","Buy & Hold":"#4ade80",
               "XGBoost-Only":"#fb923c","Random Signal":"#f87171",
               "ARIMA Strategy":"#a78bfa"}

    ax = axes[0]
    for name, res in bt_results.items():
        ec = np.array(res.get("equity_curve",[INITIAL_CAPITAL]))
        ax.plot(ec / INITIAL_CAPITAL, label=name,
                color=colors.get(name,"#999"), linewidth=1.8 if "Fusion" in name else 1.2)
    ax.set_title("Normalised Equity Curves"); ax.set_xlabel("Trading Day")
    ax.set_ylabel("Portfolio Value (×initial)"); ax.legend(fontsize=9); ax.grid(alpha=0.2)

    ax2 = axes[1]
    metrics = ["sharpe","sortino","calmar"]
    x = np.arange(len(bt_results))
    for mi, m in enumerate(metrics):
        vals = [res.get(m,0) for res in bt_results.values()]
        ax2.bar(x + mi*0.25, vals, 0.22, label=m,
                color=["#00c8ff","#4ade80","#fb923c"][mi], alpha=0.85)
    ax2.set_xticks(x+0.25); ax2.set_xticklabels(list(bt_results.keys()), rotation=25, ha="right", fontsize=9)
    ax2.set_title("Risk-Adjusted Returns"); ax2.legend(); ax2.grid(alpha=0.2, axis="y")
    ax2.axhline(0, color="white", linewidth=0.5)

    ax3 = axes[2]
    metrics2 = ["win_rate","mdd","annual_return"]
    for mi, m in enumerate(metrics2):
        vals = [abs(res.get(m,0)) for res in bt_results.values()]
        ax3.bar(x + mi*0.25, vals, 0.22, label=m,
                color=["#facc15","#f87171","#a78bfa"][mi], alpha=0.85)
    ax3.set_xticks(x+0.25); ax3.set_xticklabels(list(bt_results.keys()), rotation=25, ha="right", fontsize=9)
    ax3.set_title("Win Rate / MDD / Annual Return (%)"); ax3.legend(); ax3.grid(alpha=0.2, axis="y")

    ax4 = axes[3]
    for name, res in bt_results.items():
        ec = np.array(res.get("equity_curve",[INITIAL_CAPITAL]))
        peak = np.maximum.accumulate(ec)
        dd   = (peak - ec) / (peak + 1e-9) * 100
        ax4.plot(dd, label=name, color=colors.get(name,"#999"),
                 linewidth=1.5 if "Fusion" in name else 1.0)
    ax4.set_title("Drawdown Curves (%)"); ax4.set_xlabel("Trading Day")
    ax4.set_ylabel("Drawdown %"); ax4.legend(fontsize=9); ax4.grid(alpha=0.2)
    ax4.invert_yaxis()

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", facecolor="#080c14")
    return fig


def plot_training_history(history: dict, model_name: str, save_path: Path = None):
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history.get("train_loss",[])) + 1)
    ax1.plot(epochs, history.get("train_loss",[]), label="Train Loss", color="#00c8ff")
    ax1.plot(epochs, history.get("val_loss",[]),   label="Val Loss",   color="#fb923c")
    ax1.set_title(f"{model_name} — Loss"); ax1.legend(); ax1.grid(alpha=0.2)
    ax2.plot(epochs, history.get("val_acc",[]), label="Val Acc", color="#4ade80")
    ax2.axhline(0.5, color="#f87171", linestyle="--", label="Random baseline")
    ax2.set_title(f"{model_name} — Val Accuracy"); ax2.legend(); ax2.grid(alpha=0.2)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    return fig
