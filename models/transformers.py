"""
models/transformers.py — Transformer-based forecasting models
TFT-lite, PatchTST, iTransformer, Cross-Timeframe Transformer (proposed)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *
from models.deep_learning import DEVICE, Trainer, set_seed

# ─── POSITIONAL ENCODING ─────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200, dropout=0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.drop(x + self.pe[:, :x.size(1)])


# ─── TFT-LITE ─────────────────────────────────────────────────────────────────
# Simplified TFT: Variable Selection + Multi-head Attention + Quantile head

class GatedLinearUnit(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim * 2)

    def forward(self, x):
        out = self.fc(x)
        return out[..., :out.size(-1)//2] * torch.sigmoid(out[..., out.size(-1)//2:])


class GRN(nn.Module):
    """Gated Residual Network."""
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.fc1  = nn.Linear(dim, dim)
        self.fc2  = nn.Linear(dim, dim)
        self.glu  = GatedLinearUnit(dim)
        self.ln   = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.elu(self.fc1(x))
        h = self.drop(self.fc2(h))
        return self.ln(x + self.glu(h))


class TFTLite(nn.Module):
    """
    Simplified TFT: variable projection → Transformer encoder → sigmoid output.
    Full pytorch-forecasting TFT recommended for production.
    """
    def __init__(self, input_dim, d_model=64, nhead=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.grn        = GRN(d_model, dropout)
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)
        enc_layer       = nn.TransformerEncoderLayer(d_model, nhead, d_model*4,
                                                      dropout, batch_first=True, norm_first=True)
        self.encoder    = nn.TransformerEncoder(enc_layer, n_layers)
        self.pool       = nn.Linear(d_model, 1)   # temporal aggregation
        self.fc         = nn.Linear(1, 1)

    def forward(self, x):
        # x: (B, L, F)
        h   = self.grn(self.input_proj(x))
        h   = self.pos_enc(h)
        h   = self.encoder(h)
        attn_w = torch.softmax(self.pool(h), dim=1)   # (B, L, 1)
        ctx = (attn_w * h).sum(dim=1)                  # (B, d_model)
        return torch.sigmoid(self.fc(ctx.mean(dim=-1, keepdim=True))).squeeze(-1), attn_w.squeeze(-1)


# ─── PATCH TST ────────────────────────────────────────────────────────────────

class PatchTST(nn.Module):
    """
    Patch-based Transformer for time series (Nie et al. 2023).
    Each patch of length P is linearly projected to a token.
    """
    def __init__(self, input_dim, seq_len, patch_len=8, stride=4,
                 d_model=64, nhead=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride    = stride
        n_patches      = max(1, (seq_len - patch_len) // stride + 1)

        self.patch_proj  = nn.Linear(patch_len * input_dim, d_model)
        self.cls_token   = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_emb     = nn.Embedding(n_patches + 1, d_model)
        enc_layer        = nn.TransformerEncoderLayer(d_model, nhead, d_model*4,
                                                       dropout, batch_first=True, norm_first=True)
        self.encoder     = nn.TransformerEncoder(enc_layer, n_layers)
        self.head        = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x):
        # x: (B, L, F)
        B, L, F = x.shape
        patches = []
        for i in range(0, L - self.patch_len + 1, self.stride):
            patches.append(x[:, i:i+self.patch_len, :].reshape(B, -1))
        patches = torch.stack(patches, dim=1)   # (B, N, patch_len*F)
        h       = self.patch_proj(patches)      # (B, N, d_model)

        cls     = self.cls_token.expand(B, -1, -1)
        h       = torch.cat([cls, h], dim=1)    # (B, N+1, d_model)
        pos_ids = torch.arange(h.size(1), device=x.device)
        h       = h + self.pos_emb(pos_ids)
        h       = self.encoder(h)
        return self.head(h[:, 0]).squeeze(-1), None  # CLS token output


# ─── iTRANSFORMER ─────────────────────────────────────────────────────────────

class iTransformer(nn.Module):
    """
    Inverted Transformer (Liu et al. 2024): each variate (feature) is a token.
    Self-attention models inter-feature dependencies across time.
    """
    def __init__(self, input_dim, seq_len, d_model=64, nhead=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.feat_proj   = nn.Linear(seq_len, d_model)
        enc_layer        = nn.TransformerEncoderLayer(d_model, nhead, d_model*4,
                                                       dropout, batch_first=True, norm_first=True)
        self.encoder     = nn.TransformerEncoder(enc_layer, n_layers)
        self.head        = nn.Sequential(
            nn.Linear(d_model * input_dim, 128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, 1), nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, L, F) → transpose → (B, F, L)
        B, L, F = x.shape
        x_t = x.permute(0, 2, 1)        # (B, F, L)
        h   = self.feat_proj(x_t)        # (B, F, d_model)
        h   = self.encoder(h)            # (B, F, d_model)
        h   = h.reshape(B, -1)          # (B, F*d_model)
        return self.head(h).squeeze(-1), None


# ─── CROSS-TIMEFRAME TRANSFORMER (PROPOSED NOVEL ARCHITECTURE) ───────────────

class CrossTimeframeTransformer(nn.Module):
    """
    Proposed MTF-Transformer:
    K independent Transformer encoders (one per timeframe) →
    Cross-attention alignment (daily as query, others as key/value) →
    Fused representation → prediction head.

    Input: list of tensors [(B,L_k,F_k) for k=1..K]
    """
    def __init__(self, timeframe_dims: dict, d_model=64, nhead=4, n_layers=2, dropout=0.1):
        """
        timeframe_dims: {"daily":(L,F), "1hr":(L,F), "15min":(L,F), ...}
        """
        super().__init__()
        self.tf_names = list(timeframe_dims.keys())
        self.encoders, self.projections = nn.ModuleDict(), nn.ModuleDict()

        for name, (L, F) in timeframe_dims.items():
            self.projections[name] = nn.Linear(F, d_model)
            enc_layer = nn.TransformerEncoderLayer(d_model, nhead, d_model*2,
                                                    dropout, batch_first=True, norm_first=True)
            self.encoders[name]    = nn.TransformerEncoder(enc_layer, n_layers)

        # Cross-timeframe attention (daily as query)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.fusion_ln  = nn.LayerNorm(d_model)

        # Prediction head
        self.head = nn.Sequential(
            nn.Linear(d_model, 32), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(32, 1), nn.Sigmoid()
        )
        self.d_model = d_model

    def forward(self, inputs: dict):
        """inputs: {tf_name: tensor(B,L,F)}"""
        embeddings = {}
        for name in self.tf_names:
            x = inputs[name]
            h = self.projections[name](x)    # (B, L, d_model)
            h = self.encoders[name](h)        # (B, L, d_model)
            embeddings[name] = h.mean(dim=1)  # pooled: (B, d_model)

        # Daily as query; other timeframes as key/value
        q = embeddings.get("daily", list(embeddings.values())[0]).unsqueeze(1)  # (B,1,d)
        others = [v.unsqueeze(1) for k,v in embeddings.items() if k != "daily"]
        if others:
            kv      = torch.cat(others, dim=1)  # (B, K-1, d)
            ctx, _  = self.cross_attn(q, kv, kv)
            fused   = self.fusion_ln(embeddings.get("daily", q.squeeze(1)) + ctx.squeeze(1))
        else:
            fused = q.squeeze(1)

        return self.head(fused).squeeze(-1), fused


# ─── UNIFIED TRANSFORMER TRAINER ─────────────────────────────────────────────

def train_transformer(model_class, X_tr, y_tr, X_va, y_va,
                       input_dim, seq_len,
                       n_trials=OPTUNA_TRIALS, name="Transformer", **kwargs):
    import optuna
    from sklearn.metrics import roc_auc_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        set_seed(RANDOM_SEED)
        d_model  = trial.suggest_categorical("d_model", [32, 64, 128])
        nhead    = trial.suggest_categorical("nhead", [2, 4])
        n_layers = trial.suggest_int("n_layers", 1, 3)
        dropout  = trial.suggest_float("dropout", 0.05, 0.3)
        lr       = trial.suggest_float("lr", 1e-4, 5e-3, log=True)

        model = model_class(input_dim, seq_len, d_model=d_model,
                             nhead=nhead, n_layers=n_layers, dropout=dropout, **kwargs)
        trainer = Trainer(model, lr=lr)
        trainer.fit(X_tr, y_tr, X_va, y_va, epochs=30, verbose=False)
        return roc_auc_score(y_va, trainer.predict_proba(X_va))

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    bp = study.best_params
    print(f"  {name} best: {bp}  AUC={study.best_value:.4f}")

    set_seed(RANDOM_SEED)
    model   = model_class(input_dim, seq_len, d_model=bp["d_model"],
                          nhead=bp["nhead"], n_layers=bp["n_layers"],
                          dropout=bp["dropout"], **kwargs)
    trainer = Trainer(model, lr=bp["lr"])
    trainer.fit(X_tr, y_tr, X_va, y_va, epochs=DL_MAX_EPOCHS, verbose=True)
    return trainer, bp, study.best_value
