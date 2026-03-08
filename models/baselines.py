"""
models/baselines.py — Statistical & ML Baseline Models
Tier 1: ARIMA, GARCH(1,1), ARIMA-GARCH
Tier 2: Random Forest, XGBoost, LightGBM with Optuna HPO
"""

import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings("ignore")
from typing import Dict, Tuple, Optional
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *

# ─── TIER 1: STATISTICAL ────────────────────────────────────────────────────

def fit_arima(train_series: pd.Series, val_series: pd.Series,
              max_p=3, max_q=3) -> Dict:
    """
    ARIMA(p,d,q) with AIC-based order selection.
    Returns best model, forecast on val, directional accuracy.
    """
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller

    series = pd.concat([train_series, val_series])
    log_ret = np.log(series / series.shift(1)).dropna()

    # ADF test for d
    adf_p = adfuller(log_ret)[1]
    d = 0 if adf_p < 0.05 else 1

    best_aic, best_order, best_model = np.inf, (1,d,1), None
    print(f"  ARIMA grid search (d={d}) ...")
    for p in range(0, max_p+1):
        for q in range(0, max_q+1):
            try:
                m = ARIMA(log_ret[:len(train_series)-1], order=(p,d,q)).fit(method_kwargs={"warn_convergence":False})
                if m.aic < best_aic:
                    best_aic, best_order, best_model = m.aic, (p,d,q), m
            except: pass
    print(f"  Best ARIMA order: {best_order}  AIC={best_aic:.2f}")

    # Expanding-window 1-step forecast on val
    history = log_ret[:len(train_series)-1].tolist()
    val_ret = log_ret[len(train_series)-1:].values
    preds = []
    for t in range(len(val_ret)):
        try:
            m = ARIMA(history, order=best_order).fit(method_kwargs={"warn_convergence":False})
            fc = m.forecast(steps=1)[0]
        except:
            fc = 0.0
        preds.append(fc)
        history.append(val_ret[t])

    preds  = np.array(preds)
    actual = np.sign(val_ret)
    dir_acc = np.mean(np.sign(preds) == actual)
    print(f"  ARIMA Val Directional Accuracy: {dir_acc:.4f}")
    return {"model": best_model, "order": best_order, "aic": best_aic,
            "val_preds": preds, "dir_acc": dir_acc}


def fit_garch(train_series: pd.Series) -> Dict:
    """GARCH(1,1) conditional volatility model."""
    from arch import arch_model
    log_ret = np.log(train_series / train_series.shift(1)).dropna() * 100
    gm = arch_model(log_ret, vol="Garch", p=1, q=1, dist="normal", mean="Zero")
    res = gm.fit(disp="off", show_warning=False)
    print(f"  GARCH(1,1) — ω={res.params['omega']:.6f}  α={res.params['alpha[1]']:.4f}  β={res.params['beta[1]']:.4f}")
    print(f"  α+β = {res.params['alpha[1]']+res.params['beta[1]']:.4f} (stationarity: <1 required)")
    return {"model": res, "params": res.params.to_dict(),
            "aic": res.aic, "bic": res.bic}


# ─── TIER 2: ML MODELS ──────────────────────────────────────────────────────

def _make_flat(X: np.ndarray) -> np.ndarray:
    """Flatten 3-D sequence tensor to 2-D for tree models."""
    B, L, F = X.shape
    return X.reshape(B, L * F)


def train_random_forest(X_tr, y_tr, X_va, y_va, n_trials=OPTUNA_TRIALS) -> Dict:
    import optuna
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X_tr2, X_va2 = _make_flat(X_tr), _make_flat(X_va)

    def objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 400),
            "max_depth":       trial.suggest_int("max_depth", 4, 16),
            "min_samples_leaf":trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features":    trial.suggest_categorical("max_features", ["sqrt","log2", 0.5]),
            "random_state":    RANDOM_SEED, "n_jobs": -1,
        }
        m = RandomForestClassifier(**params)
        m.fit(X_tr2, y_tr)
        return roc_auc_score(y_va, m.predict_proba(X_va2)[:,1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params | {"random_state": RANDOM_SEED, "n_jobs": -1}
    model = RandomForestClassifier(**best)
    model.fit(X_tr2, y_tr)
    val_auc = roc_auc_score(y_va, model.predict_proba(X_va2)[:,1])
    val_acc = np.mean(model.predict(X_va2) == y_va)
    print(f"  RF  Val AUC={val_auc:.4f}  Acc={val_acc:.4f}  params={best}")
    return {"model": model, "params": best, "val_auc": val_auc, "val_acc": val_acc,
            "feature_importances": model.feature_importances_}


def train_xgboost(X_tr, y_tr, X_va, y_va, n_trials=OPTUNA_TRIALS) -> Dict:
    import optuna
    from xgboost import XGBClassifier
    from sklearn.metrics import roc_auc_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X_tr2, X_va2 = _make_flat(X_tr), _make_flat(X_va)

    def objective(trial):
        params = {
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators":     trial.suggest_int("n_estimators", 100, 500),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "eval_metric": "logloss", "random_state": RANDOM_SEED,
            "verbosity": 0, "use_label_encoder": False,
        }
        m = XGBClassifier(**params)
        m.fit(X_tr2, y_tr, eval_set=[(X_va2, y_va)], verbose=False,
              early_stopping_rounds=20)
        return roc_auc_score(y_va, m.predict_proba(X_va2)[:,1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params | {"eval_metric":"logloss","random_state":RANDOM_SEED,
                                  "verbosity":0,"use_label_encoder":False}
    model = XGBClassifier(**best)
    model.fit(X_tr2, y_tr, eval_set=[(X_va2, y_va)], verbose=False, early_stopping_rounds=20)
    val_auc = roc_auc_score(y_va, model.predict_proba(X_va2)[:,1])
    val_acc = np.mean(model.predict(X_va2) == y_va)
    print(f"  XGB Val AUC={val_auc:.4f}  Acc={val_acc:.4f}")
    return {"model": model, "params": best, "val_auc": val_auc, "val_acc": val_acc}


def train_lightgbm(X_tr, y_tr, X_va, y_va, n_trials=OPTUNA_TRIALS) -> Dict:
    import optuna
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X_tr2, X_va2 = _make_flat(X_tr), _make_flat(X_va)

    def objective(trial):
        params = {
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators":    trial.suggest_int("n_estimators", 100, 500),
            "max_depth":       trial.suggest_int("max_depth", 3, 12),
            "num_leaves":      trial.suggest_int("num_leaves", 15, 127),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "min_child_samples":trial.suggest_int("min_child_samples", 5, 50),
            "random_state": RANDOM_SEED, "verbosity": -1,
        }
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr2, y_tr, eval_set=[(X_va2, y_va)],
              callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)])
        return roc_auc_score(y_va, m.predict_proba(X_va2)[:,1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params | {"random_state": RANDOM_SEED, "verbosity": -1}
    model = lgb.LGBMClassifier(**best)
    model.fit(X_tr2, y_tr)
    val_auc = roc_auc_score(y_va, model.predict_proba(X_va2)[:,1])
    val_acc = np.mean(model.predict(X_va2) == y_va)
    print(f"  LGB Val AUC={val_auc:.4f}  Acc={val_acc:.4f}")
    return {"model": model, "params": best, "val_auc": val_auc, "val_acc": val_acc}


def predict_ml(model_dict: Dict, X: np.ndarray) -> np.ndarray:
    """Get probability predictions from a tree model."""
    X2 = _make_flat(X)
    return model_dict["model"].predict_proba(X2)[:, 1]
