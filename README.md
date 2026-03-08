# UEFI — Unified Explainable Financial Intelligence
**MTech Research · Explainable Deep Learning for Financial Time-Series Forecasting**  
NSE/BSE India · Data Span: January 2000 – March 2026

---

## 🚀 Quick Start (Google Colab)

1. **Upload this folder** to your Google Drive, or push to GitHub
2. Open `notebooks/UEFI_FinForecast_Master.ipynb` in Colab
3. Set Runtime → **GPU (T4 or A100)**
4. Run cells in order — each phase prints results and saves outputs

---

## 📁 Project Structure

```
finforecast/
├── config.py                          ← All hyperparameters & paths
├── requirements.txt
├── data/
│   ├── ingestion.py                   ← yfinance, Kite Connect, True Data
│   └── preprocessing.py               ← Cleaning, targets, splits, sequences
├── features/
│   ├── engineering.py                 ← 80+ features via ta library
│   └── selection_and_patterns.py      ← Ensemble feature selection + 15 patterns + PFE
├── models/
│   ├── baselines.py                   ← ARIMA, GARCH, RF, XGBoost, LightGBM
│   ├── deep_learning.py               ← LSTM, GRU, AttentionLSTM, AttentionGRU, CNN
│   └── transformers.py                ← TFT-Lite, PatchTST, iTransformer, MTF-Transformer★
├── core_modules.py                    ← SHAPExplainer, RiskQuantifier, FusionEngine
├── evaluation/
│   └── metrics.py                     ← BacktestEngine, ResultsRecorder, plots
├── notebooks/
│   └── UEFI_FinForecast_Master.ipynb  ← MASTER NOTEBOOK — run this
├── outputs/
│   ├── data/                          ← Cached parquet files
│   ├── figures/                       ← All plots
│   ├── results/                       ← JSON + CSV metrics
│   └── reports/                       ← chapter4_results.csv + .tex
└── saved_models/                      ← .pt model checkpoints
```

---

## 🔑 API Keys (Optional)

| Provider | Use | Cost | Where to get |
|---|---|---|---|
| Zerodha Kite Connect | Live intraday 1-min/5-min | ₹2,000/month | kite.trade/api |
| True Data | Deep intraday history (5-min 3yr, 15-min 5yr) | ₹500/month | truedata.in |
| Yahoo Finance (yfinance) | Daily data 2000–2026 | Free | Built-in |

Set keys in Colab Cell 1, or via `os.environ` before importing config.

---

## 📊 Phase-Wise Output Files

| Phase | Output File |
|---|---|
| 2 | `outputs/figures/phase2_return_dist.png` |
| 4 | `outputs/figures/phase4_xgb_shap.png` |
| 5 | `outputs/figures/phase5_*_history.png` |
| 7 | `outputs/figures/phase7_gradcam.png` |
| 10 | `outputs/figures/phase10_equity_curves.png` |
| 12 | `outputs/figures/phase12_final_equity.png` |
| All | `outputs/results/all_results.json` |
| Chapter 4 | `outputs/reports/chapter4_results.csv` |
| LaTeX | `outputs/reports/chapter4_table.tex` |

---

## ⚡ Fusion Score Formula

```
S_t = (2·p_t − 1) × α_t × (1 − R_t) + δ · A_t

BUY  if S_t > τ₁  (+0.15 normal / +0.225 high-risk)
SELL if S_t < τ₂  (−0.15 normal / −0.225 high-risk)
HOLD otherwise
```

---

## 📚 Key References

- Fischer & Krauss (2018) — LSTM for financial forecasting  
- Lim et al. (2021) — Temporal Fusion Transformers  
- Nie et al. (2023) — PatchTST  
- Liu et al. (2024) — iTransformer  
- Lundberg & Lee (2017) — SHAP  
- Selvaraju et al. (2017) — Grad-CAM  
- Bollerslev (1986) — GARCH  
