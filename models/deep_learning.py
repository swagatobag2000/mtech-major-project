"""
models/deep_learning.py — PyTorch LSTM, GRU, Attention variants + CNN
Tier 3: LSTM, AttentionLSTM, GRU, AttentionGRU
Tier 4A: CandlestickCNN with Grad-CAM
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import warnings; warnings.filterwarnings("ignore")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=RANDOM_SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ─── BAHDANAU ATTENTION ──────────────────────────────────────────────────────

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: (B, L, H)
        energy  = torch.tanh(self.W(hidden_states))   # (B, L, H)
        scores  = self.v(energy).squeeze(-1)           # (B, L)
        weights = F.softmax(scores, dim=-1)            # (B, L) — α
        context = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)  # (B, H)
        return context, weights


# ─── LSTM ────────────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)            # (B, L, H)
        out    = self.drop(out[:, -1, :])# last timestep
        return torch.sigmoid(self.fc(out)).squeeze(-1), None  # (B,), no attn


class AttentionLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.attn = BahdanauAttention(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _       = self.lstm(x)
        ctx, weights = self.attn(out)
        ctx          = self.drop(ctx)
        return torch.sigmoid(self.fc(ctx)).squeeze(-1), weights


class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out    = self.drop(out[:, -1, :])
        return torch.sigmoid(self.fc(out)).squeeze(-1), None


class AttentionGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru  = nn.GRU(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.attn = BahdanauAttention(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _       = self.gru(x)
        ctx, weights = self.attn(out)
        ctx          = self.drop(ctx)
        return torch.sigmoid(self.fc(ctx)).squeeze(-1), weights


# ─── TRAINER ─────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, model, lr=DL_LR, weight_decay=DL_WEIGHT_DECAY, device=DEVICE):
        self.model   = model.to(device)
        self.device  = device
        self.opt     = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(
                           self.opt, factor=DL_LR_FACTOR, patience=DL_LR_PATIENCE)
        self.history = {"train_loss": [], "val_loss": [], "val_acc": []}

    def _loader(self, X, y, batch_size=DL_BATCH_SIZE, shuffle=True):
        ds = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def fit(self, X_tr, y_tr, X_va, y_va, epochs=DL_MAX_EPOCHS,
            patience=DL_EARLY_STOP, verbose=True):
        tr_ldr = self._loader(X_tr, y_tr, shuffle=True)
        va_ldr = self._loader(X_va, y_va, shuffle=False)
        best_val, no_improve = np.inf, 0
        best_state = None

        for ep in range(1, epochs+1):
            self.model.train()
            tr_losses = []
            for xb, yb in tr_ldr:
                xb, yb = xb.to(self.device), yb.to(self.device)
                self.opt.zero_grad()
                pred, _ = self.model(xb)
                loss = F.binary_cross_entropy(pred.clamp(1e-7, 1-1e-7), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), DL_GRAD_CLIP)
                self.opt.step()
                tr_losses.append(loss.item())

            # Validation
            val_loss, val_acc = self._evaluate(va_ldr)
            self.sched.step(val_loss)
            self.history["train_loss"].append(np.mean(tr_losses))
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            if verbose and ep % 10 == 0:
                lr_now = self.opt.param_groups[0]['lr']
                print(f"    Ep {ep:3d} | tr_loss={np.mean(tr_losses):.4f} | "
                      f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | lr={lr_now:.6f}")

            if val_loss < best_val:
                best_val = val_loss
                no_improve = 0
                best_state = {k: v.cpu().clone() for k,v in self.model.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= patience:
                    if verbose: print(f"    Early stop at epoch {ep}")
                    break

        if best_state:
            self.model.load_state_dict(best_state)
        return self.history

    @torch.no_grad()
    def _evaluate(self, loader):
        self.model.eval()
        losses, preds, targets = [], [], []
        for xb, yb in loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            pred, _ = self.model(xb)
            loss = F.binary_cross_entropy(pred.clamp(1e-7, 1-1e-7), yb)
            losses.append(loss.item())
            preds.extend(pred.cpu().numpy())
            targets.extend(yb.cpu().numpy())
        acc = np.mean((np.array(preds) > 0.5) == np.array(targets))
        return np.mean(losses), acc

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        loader = self._loader(X, np.zeros(len(X)), shuffle=False)
        probs = []
        for xb, _ in loader:
            xb = xb.to(self.device)
            pred, _ = self.model(xb)
            probs.extend(pred.cpu().numpy())
        return np.array(probs)

    @torch.no_grad()
    def predict_with_attention(self, X: np.ndarray):
        """Returns (probs, attention_weights) — attention is None for non-attention models."""
        self.model.eval()
        loader = self._loader(X, np.zeros(len(X)), shuffle=False)
        probs, attn = [], []
        for xb, _ in loader:
            xb = xb.to(self.device)
            pred, w = self.model(xb)
            probs.extend(pred.cpu().numpy())
            if w is not None:
                attn.extend(w.cpu().numpy())
        return np.array(probs), np.array(attn) if attn else None

    def save(self, path: str):
        torch.save({
            "model_state": self.model.state_dict(),
            "history": self.history,
        }, path)
        print(f"  ✔ Saved: {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.history = ckpt.get("history", {})


# ─── OPTUNA HPO FOR DL ───────────────────────────────────────────────────────

def optuna_dl(model_class, X_tr, y_tr, X_va, y_va,
              input_dim, n_trials=OPTUNA_TRIALS, epochs=40, name="DL"):
    import optuna
    from sklearn.metrics import roc_auc_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        set_seed(RANDOM_SEED)
        hidden = trial.suggest_categorical("hidden_dim", DL_HIDDEN_SIZES)
        layers = trial.suggest_int("num_layers", 1, 3)
        drop   = trial.suggest_float("dropout", *DL_DROPOUT_RANGE)
        lr     = trial.suggest_float("lr", *DL_LR_RANGE, log=True)

        model   = model_class(input_dim, hidden, layers, drop)
        trainer = Trainer(model, lr=lr)
        trainer.fit(X_tr, y_tr, X_va, y_va, epochs=epochs, verbose=False)
        probs   = trainer.predict_proba(X_va)
        return roc_auc_score(y_va, probs)

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    bp = study.best_params
    print(f"  {name} best HPO: {bp}  AUC={study.best_value:.4f}")

    # Retrain with best params
    set_seed(RANDOM_SEED)
    model   = model_class(input_dim, bp["hidden_dim"], bp["num_layers"], bp["dropout"])
    trainer = Trainer(model, lr=bp["lr"])
    trainer.fit(X_tr, y_tr, X_va, y_va, epochs=DL_MAX_EPOCHS, verbose=True)
    return trainer, bp, study.best_value


# ─── CANDLESTICK CNN ─────────────────────────────────────────────────────────

class CandlestickRenderer:
    """Render a window of OHLCV bars as an (C,H,W) image tensor."""
    def __init__(self, img_size=CNN_IMAGE_SIZE, window=CNN_WINDOW):
        self.img_size = img_size
        self.window   = window

    def render(self, ohlcv: np.ndarray) -> np.ndarray:
        """ohlcv: (W,5) array [O,H,L,C,V] → (3,H,W) float32 image."""
        W   = self.window
        H   = self.img_size
        img = np.zeros((3, H, W), dtype=np.float32)

        O,Hi,L,C,V = ohlcv[:,0],ohlcv[:,1],ohlcv[:,2],ohlcv[:,3],ohlcv[:,4]
        pmin, pmax = min(L.min(), O.min()), max(Hi.max(), C.max())
        rng = max(pmax - pmin, 1e-9)
        vmax = max(V.max(), 1)

        def to_row(p):
            return max(0, min(H-1, H - 1 - int((p - pmin)/rng * (H-1))))

        for col in range(W):
            r_h = to_row(Hi[col]); r_l = to_row(L[col])
            r_o = to_row(O[col]);  r_c = to_row(C[col])
            bullish = C[col] >= O[col]
            body_top    = min(r_o, r_c); body_bot = max(r_o, r_c)
            channel     = 1 if bullish else 0  # green=1, red=0
            # Wick
            img[channel, r_h:r_l+1, col] = 0.5
            # Body
            img[channel, body_top:body_bot+1, col] = 1.0
            # Volume (channel 2)
            vol_h = H - 1 - int(V[col]/vmax * (H//4))
            img[2, vol_h:H, col] = V[col]/vmax

        return img

    def make_dataset(self, df: pd.DataFrame) -> Tuple:
        """Build image dataset from OHLCV DataFrame. Returns (X_img, y)."""
        from data.preprocessing import add_targets
        if "target_cls" not in df.columns:
            df = add_targets(df)
        df = df.dropna(subset=["open","high","low","close","volume","target_cls"])
        cols = ["open","high","low","close","volume"]
        arr  = df[cols].values
        tgt  = df["target_cls"].values

        imgs, ys = [], []
        for i in range(self.window, len(arr)-1):
            seg = arr[i-self.window:i]
            imgs.append(self.render(seg))
            ys.append(tgt[i])
        return np.array(imgs, dtype=np.float32), np.array(ys, dtype=np.float32)


class CandlestickCNN(nn.Module):
    def __init__(self, img_size=CNN_IMAGE_SIZE):
        super().__init__()
        def block(ci, co, k=3, p=1):
            return nn.Sequential(
                nn.Conv2d(ci, co, k, padding=p), nn.BatchNorm2d(co), nn.ReLU(),
                nn.MaxPool2d(2)
            )
        self.conv = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        self.gradients = None  # for Grad-CAM

    def activations_hook(self, grad):
        self.gradients = grad

    def forward(self, x):
        # Register hook on last conv output for Grad-CAM
        feats = x
        for layer in self.conv[:-1]:
            feats = layer(feats)
        if feats.requires_grad:
            feats.register_hook(self.activations_hook)
        feats = self.conv[-1](feats)
        return self.fc(feats).squeeze(-1), feats

    def get_gradcam(self, x: torch.Tensor):
        """Compute Grad-CAM heatmap for input x (1,C,H,W)."""
        self.eval()
        x = x.requires_grad_(True)
        pred, feats = self.forward(x)
        self.zero_grad()
        pred.backward()
        grads = self.gradients                  # (1, C, h, w)
        if grads is None: return None
        weights = grads.mean(dim=(2, 3), keepdim=True)  # α_k
        cam = (weights * feats).sum(dim=1).squeeze()     # (h, w)
        cam = F.relu(cam)
        cam = cam / (cam.max() + 1e-9)
        return cam.detach().cpu().numpy()


def train_cnn(X_img, y, X_img_val, y_val,
              epochs=CNN_EPOCHS, lr=CNN_LR, batch=CNN_BATCH) -> Tuple:
    set_seed(RANDOM_SEED)
    model = CandlestickCNN(CNN_IMAGE_SIZE).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)

    tr_ds = TensorDataset(torch.FloatTensor(X_img), torch.FloatTensor(y))
    va_ds = TensorDataset(torch.FloatTensor(X_img_val), torch.FloatTensor(y_val))
    tr_ld = DataLoader(tr_ds, batch_size=batch, shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=batch, shuffle=False)

    best_acc, history = 0, {"val_acc": [], "val_loss": []}
    best_state = None

    for ep in range(1, epochs+1):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred, _ = model(xb)
            F.binary_cross_entropy(pred.clamp(1e-7,1-1e-7), yb).backward()
            opt.step()

        # Val
        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for xb, yb in va_ld:
                pred, _ = model(xb.to(DEVICE))
                vp.extend(pred.cpu()); vt.extend(yb)
        vp, vt = np.array(vp), np.array(vt)
        val_acc  = np.mean((vp > 0.5) == vt)
        val_loss = float(F.binary_cross_entropy(torch.FloatTensor(vp).clamp(1e-7,1-1e-7), torch.FloatTensor(vt)))
        sched.step(val_loss)
        history["val_acc"].append(val_acc); history["val_loss"].append(val_loss)

        if val_acc > best_acc:
            best_acc   = val_acc
            best_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}
        if ep % 10 == 0:
            print(f"    CNN Ep {ep:3d}  val_acc={val_acc:.4f}")

    if best_state: model.load_state_dict(best_state)
    print(f"  ✔ CNN best val_acc={best_acc:.4f}")
    return model, history
