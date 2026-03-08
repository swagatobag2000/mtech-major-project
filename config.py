"""
config.py — Central Configuration for UEFI Framework
All hyperparameters, paths, and constants in one place.
"""

import os
from pathlib import Path

# ─── REPRODUCIBILITY ────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ─── PATHS ──────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
DATA_DIR        = BASE_DIR / "outputs" / "data"
MODEL_DIR       = BASE_DIR / "saved_models"
RESULTS_DIR     = BASE_DIR / "outputs" / "results"
FIGURES_DIR     = BASE_DIR / "outputs" / "figures"
REPORTS_DIR     = BASE_DIR / "outputs" / "reports"

for d in [DATA_DIR, MODEL_DIR, RESULTS_DIR, FIGURES_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── DATA ───────────────────────────────────────────────────────────────────
# Universe: Nifty 50 large-cap stocks (add/remove as needed)
NSE_TICKERS = [
    "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
    "HINDUNILVR.NS","SBIN.NS","BAJFINANCE.NS","BHARTIARTL.NS","KOTAKBANK.NS",
    "WIPRO.NS","AXISBANK.NS","MARUTI.NS","TITAN.NS","SUNPHARMA.NS",
]

DATA_START         = "2000-01-01"
DATA_END           = "2026-03-07"
TRAIN_RATIO        = 0.70
VAL_RATIO          = 0.15
TEST_RATIO         = 0.15
MISSING_FILL_LIMIT = 2          # max consecutive NaN days to forward-fill
OUTLIER_LOWER_PCT  = 0.5
OUTLIER_UPPER_PCT  = 99.5
MIN_TRADING_DAYS   = 1250       # minimum history per ticker

# ─── FEATURE ENGINEERING ────────────────────────────────────────────────────
SMA_WINDOWS   = [5, 10, 20, 50, 200]
EMA_WINDOWS   = [9, 12, 20, 26, 50]
RSI_PERIOD    = 14
MACD_FAST     = 12
MACD_SLOW     = 26
MACD_SIGNAL   = 9
BB_WINDOW     = 20
BB_STD        = 2
ATR_PERIOD    = 14
STOCH_WINDOW  = 14
CCI_WINDOW    = 20
WILLIAMS_WINDOW = 14
ROC_WINDOWS   = [5, 10, 20]
VOL_WINDOWS   = [5, 10, 20, 60]
LAG_RETURNS   = list(range(1, 11)) + [15, 20]  # lag 1-10, 15, 20
VOL_LAG_STEPS = [1, 2, 3, 5]

# ─── FEATURE SELECTION ──────────────────────────────────────────────────────
VARIANCE_THRESHOLD  = 0.005
CORR_THRESHOLD      = 0.92
TOP_K_SELECTORS     = 40        # top-K per selector
MIN_VOTES           = 2         # features need ≥ 2 votes to be retained

# ─── SEQUENCE GENERATION ────────────────────────────────────────────────────
SEQUENCE_LENGTH     = 20        # primary (L=20 trading days)
SEQUENCE_LENGTH_LONG = 60       # long-range (L=60 trading days)

# ─── CANDLESTICK PATTERNS ───────────────────────────────────────────────────
PATTERN_DOJI_BODY_RATIO       = 0.05
PATTERN_MARUBOZU_BODY_RATIO   = 0.90
PATTERN_HAMMER_SHADOW_RATIO   = 2.0
PATTERN_SMALL_BODY_RATIO      = 0.30

# ─── CNN ────────────────────────────────────────────────────────────────────
CNN_IMAGE_SIZE    = 64          # 64×64 images (lighter than 128 for Colab)
CNN_WINDOW        = 50          # bars per image
CNN_CHANNELS      = 3
CNN_EPOCHS        = 30
CNN_LR            = 1e-3
CNN_BATCH         = 32

# ─── DEEP LEARNING ──────────────────────────────────────────────────────────
DL_HIDDEN_SIZES   = [64, 128, 256]
DL_LAYERS         = [1, 2, 3]
DL_DROPOUT        = 0.20
DL_DROPOUT_RANGE  = (0.10, 0.40)
DL_BATCH_SIZE     = 64
DL_MAX_EPOCHS     = 100
DL_EARLY_STOP     = 15
DL_LR             = 1e-3
DL_LR_RANGE       = (1e-4, 5e-3)
DL_WEIGHT_DECAY   = 1e-4
DL_GRAD_CLIP      = 1.0
DL_LR_FACTOR      = 0.5
DL_LR_PATIENCE    = 5
OPTUNA_TRIALS     = 20          # 20 trials for Colab (30 for local)

# ─── RISK ────────────────────────────────────────────────────────────────────
RISK_VOL_WINDOW       = 20
RISK_VAR_CONFIDENCE   = 0.95
RISK_HIGH_VOL_PCTILE  = 80      # 80th pctile triggers high-risk regime
RISK_TIGHTEN_FACTOR   = 1.5

# ─── FUSION THRESHOLDS ───────────────────────────────────────────────────────
FUSION_TAU1_DEFAULT   = 0.15    # Buy threshold
FUSION_TAU2_DEFAULT   = -0.15   # Sell threshold
FUSION_TAU1_HIGH_RISK = 0.225
FUSION_TAU2_HIGH_RISK = -0.225
SHAP_DELTA_SCALE      = 0.10
PFE_ADJ_SCALE         = 0.05
FUSION_W1             = 0.50    # additive form weight for forecast_prob
FUSION_W2             = 0.30    # additive form weight for pattern
FUSION_W3             = 0.20    # additive form weight for risk

# ─── BACKTESTING ─────────────────────────────────────────────────────────────
INITIAL_CAPITAL       = 100_000.0   # ₹1,00,000
TRANSACTION_COST      = 0.001       # 0.10% per side
SLIPPAGE              = 0.0005      # 0.05% per trade
RISK_FREE_RATE_ANNUAL = 0.065       # 6.5% India Govt bond
TRADING_DAYS_YEAR     = 252

# ─── API KEYS (fill in or use env vars) ──────────────────────────────────────
KITE_API_KEY    = os.getenv("KITE_API_KEY", "YOUR_KITE_API_KEY")
KITE_API_SECRET = os.getenv("KITE_API_SECRET", "YOUR_KITE_API_SECRET")
TRUEDATA_USER   = os.getenv("TRUEDATA_USER", "YOUR_TRUEDATA_USER")
TRUEDATA_PASS   = os.getenv("TRUEDATA_PASS", "YOUR_TRUEDATA_PASS")

# ─── INTRADAY TIMEFRAMES ─────────────────────────────────────────────────────
INTRADAY_TIMEFRAMES = {
    "1min":  {"interval": "1m",  "yf_interval": "1m",  "seq_len": 120},
    "5min":  {"interval": "5m",  "yf_interval": "5m",  "seq_len": 78},
    "15min": {"interval": "15m", "yf_interval": "15m", "seq_len": 52},
    "1hr":   {"interval": "60m", "yf_interval": "60m", "seq_len": 20},
    "daily": {"interval": "1d",  "yf_interval": "1d",  "seq_len": 60},
}
