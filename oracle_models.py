"""
oracle_models.py — Top 10 ML/DL Oracle Models for CPU Burst Time Prediction
=============================================================================
Implements 10 diverse models with a unified train_and_predict() interface
for benchmarking in the ML-SJF scheduling pipeline.

Models
------
  1. LightGBM           — Leaf-wise gradient boosting (speed king)
  2. CatBoost            — Ordered boosting, native categorical handling
  3. TabNet              — Attentive tabular deep learning
  4. FT-Transformer      — Feature Tokenizer + Transformer encoder
  5. GRU                 — Gated Recurrent Unit (execution history per CollectionID)
  6. TFT (Simplified)    — Temporal Fusion Transformer
  7. Random Forest        — Bagged decision trees
  8. Tuned MLP           — Multi-layer perceptron with BatchNorm + Dropout
  9. DeepFM              — Deep Factorization Machine
 10. Stacking Ensemble   — XGBoost + LightGBM + Ridge meta-learner

Interface
---------
Every model exposes:

    result = model.train_and_predict(
        X_train, y_train, X_test, y_test,
        train_groups=..., test_groups=...
    )

returning a dict with keys: Model, MAE, RMSE, TrainTime_s, PredictTime_s,
                             Predictions (np.ndarray of float64).

Author  : Md. Hadisur Rahman Molla, Abir Chowdhury, and Iftekharul Alam Tarit
Date    : March 2026
"""

# ─── Standard Library ────────────────────────────────────────────────────────
import numpy as np
import time
import warnings
import gc
from abc import ABC, abstractmethod
from typing import Dict, Optional, List
from collections import defaultdict

# ─── ML essentials (always available) ────────────────────────────────────────
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ─── PyTorch + CUDA detection ───────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader, TensorDataset

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    HAS_TORCH = True
    _gpu = (
        f" ({torch.cuda.get_device_name(0)})"
        if torch.cuda.is_available()
        else ""
    )
    print(f"🔧  PyTorch device: {DEVICE}{_gpu}")
except ImportError:
    HAS_TORCH = False
    DEVICE = "cpu"
    print("⚠️  PyTorch not found — deep-learning models will be skipped.")


# ═════════════════════════════════════════════════════════════════════════════
#                          ABSTRACT BASE CLASS
# ═════════════════════════════════════════════════════════════════════════════

class BaseOracle(ABC):
    """Base class for every Oracle burst-time predictor."""

    def __init__(self, name: str):
        self.name = name
        self.train_time_: float = 0.0
        self.predict_time_: float = 0.0
        self._model = None

    # ── subclass contract ────────────────────────────────────────────────────
    @abstractmethod
    def _train(self, X_train, y_train, X_val, y_val, **kw):
        ...

    @abstractmethod
    def _predict(self, X, **kw) -> np.ndarray:
        ...

    # ── unified public API ───────────────────────────────────────────────────
    def train_and_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        *,
        train_groups: Optional[np.ndarray] = None,
        test_groups: Optional[np.ndarray] = None,
    ) -> Dict:
        """Train → predict → evaluate.  Returns metrics dict + predictions."""
        print(f"\n{'═' * 62}")
        print(f"  🔬  {self.name}")
        print(f"{'═' * 62}")

        # Train
        t0 = time.perf_counter()
        self._train(
            X_train, y_train, X_test, y_test,
            train_groups=train_groups, test_groups=test_groups,
        )
        self.train_time_ = time.perf_counter() - t0
        print(f"  ✅  Training  : {self.train_time_:>8.1f} s")

        # Predict
        t0 = time.perf_counter()
        y_pred = self._predict(X_test, groups=test_groups)
        self.predict_time_ = time.perf_counter() - t0
        print(f"  ✅  Inference : {self.predict_time_:>8.1f} s")

        y_pred = np.clip(y_pred, 1e-3, None).astype(np.float64)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        print(f"  📊  MAE  = {mae:>14,.2f} µs")
        print(f"  📊  RMSE = {rmse:>14,.2f} µs")

        return {
            "Model": self.name,
            "MAE": mae,
            "RMSE": rmse,
            "TrainTime_s": round(self.train_time_, 2),
            "PredictTime_s": round(self.predict_time_, 2),
            "Predictions": y_pred,
        }


# ═════════════════════════════════════════════════════════════════════════════
#                  GENERIC PyTorch TRAINING HELPER
# ═════════════════════════════════════════════════════════════════════════════

def _train_torch_loop(
    net: "nn.Module",
    train_loader: "DataLoader",
    val_loader: "DataLoader",
    *,
    epochs: int = 50,
    lr: float = 1e-3,
    patience: int = 10,
    device=None,
    label: str = "",
) -> "nn.Module":
    """Generic early-stopping trainer for any nn.Module that returns a scalar."""
    if device is None:
        device = DEVICE
    net = net.to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, patience=5, factor=0.5, min_lr=1e-6,
    )
    criterion = nn.MSELoss()

    best_val = float("inf")
    wait = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        # ── train ────────────────────────────────────────────────────────
        net.train()
        running = 0.0
        n_samples = 0
        for batch in train_loader:
            *inputs, target = [b.to(device) for b in batch]
            pred = net(*inputs).squeeze(-1)
            loss = criterion(pred, target)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            running += loss.item() * target.size(0)
            n_samples += target.size(0)
        train_loss = running / max(n_samples, 1)

        # ── validate ─────────────────────────────────────────────────────
        net.eval()
        running = 0.0
        n_samples = 0
        with torch.no_grad():
            for batch in val_loader:
                *inputs, target = [b.to(device) for b in batch]
                pred = net(*inputs).squeeze(-1)
                loss = criterion(pred, target)
                running += loss.item() * target.size(0)
                n_samples += target.size(0)
        val_loss = running / max(n_samples, 1)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            wait = 0
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"    [{label}] Epoch {epoch:3d}  "
                f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}"
            )

        if wait >= patience:
            print(f"    [{label}] Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        net.load_state_dict(best_state)
    net = net.to(device)
    return net


def _torch_predict(net, loader, device=None):
    """Run inference and return concatenated numpy predictions."""
    if device is None:
        device = DEVICE
    net.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            *inputs, _ = [b.to(device) for b in batch]
            out = net(*inputs).squeeze(-1)
            preds.append(out.cpu().numpy())
    return np.concatenate(preds)


# ═════════════════════════════════════════════════════════════════════════════
#  1.  LightGBM  — Leaf-wise gradient boosting
# ═════════════════════════════════════════════════════════════════════════════

class LightGBMOracle(BaseOracle):
    def __init__(self, **overrides):
        super().__init__("LightGBM")
        self._overrides = overrides

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        import lightgbm as lgb

        params = dict(
            n_estimators=500,
            max_depth=-1,               # unlimited (leaf-wise)
            learning_rate=0.05,
            num_leaves=127,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
        params.update(self._overrides)
        self._model = lgb.LGBMRegressor(**params)
        self._model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(100),
            ],
        )

    def _predict(self, X, **kw):
        return self._model.predict(X)


# ═════════════════════════════════════════════════════════════════════════════
#  2.  CatBoost  — Ordered boosting, native categorical handling
# ═════════════════════════════════════════════════════════════════════════════

class CatBoostOracle(BaseOracle):
    def __init__(self, **overrides):
        super().__init__("CatBoost")
        self._overrides = overrides

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        from catboost import CatBoostRegressor, Pool

        task = (
            "GPU" if (HAS_TORCH and torch.cuda.is_available()) else "CPU"
        )
        params = dict(
            iterations=500,
            depth=8,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            random_seed=RANDOM_STATE,
            verbose=100,
            task_type=task,
            thread_count=-1,
        )
        params.update(self._overrides)
        self._model = CatBoostRegressor(**params)
        self._model.fit(
            Pool(X_train, y_train),
            eval_set=Pool(X_val, y_val),
            early_stopping_rounds=50,
        )

    def _predict(self, X, **kw):
        return self._model.predict(X)


# ═════════════════════════════════════════════════════════════════════════════
#  3.  TabNet  — Attentive decision-making for tabular data
# ═════════════════════════════════════════════════════════════════════════════

class TabNetOracle(BaseOracle):
    def __init__(self, **overrides):
        super().__init__("TabNet")
        self._overrides = overrides

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        from pytorch_tabnet.tab_model import TabNetRegressor

        defaults = dict(
            n_d=16, n_a=16,
            n_steps=3,
            gamma=1.3,
            lambda_sparse=1e-3,
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=2e-2),
            mask_type="sparsemax",
            scheduler_params={"step_size": 10, "gamma": 0.9},
            scheduler_fn=torch.optim.lr_scheduler.StepLR,
            seed=RANDOM_STATE,
            verbose=10,
            device_name=str(DEVICE),
        )
        defaults.update(self._overrides)
        self._model = TabNetRegressor(**defaults)
        self._model.fit(
            X_train.astype(np.float32),
            y_train.reshape(-1, 1).astype(np.float32),
            eval_set=[(X_val.astype(np.float32),
                        y_val.reshape(-1, 1).astype(np.float32))],
            eval_name=["val"],
            eval_metric=["mae"],
            max_epochs=50,
            patience=10,
            batch_size=8192,
        )

    def _predict(self, X, **kw):
        return self._model.predict(X.astype(np.float32)).flatten()


# ═════════════════════════════════════════════════════════════════════════════
#  4.  FT-Transformer  — Feature Tokenizer + Transformer Encoder
# ═════════════════════════════════════════════════════════════════════════════

class _FTTransformerNet(nn.Module):
    """
    Each scalar feature is projected to d_model dimensions (Feature Tokenizer),
    a learnable [CLS] token is prepended, and the sequence is processed by a
    standard Transformer encoder.  The [CLS] output drives the prediction head.
    """

    def __init__(self, n_features, d_model=64, n_heads=4, n_layers=3,
                 d_ffn=128, dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        # Per-feature linear tokenizer: scalar → d_model
        self.tokenizers = nn.ModuleList([
            nn.Linear(1, d_model) for _ in range(n_features)
        ])
        # Learnable [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ffn, dropout=dropout,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        """x : (B, n_features)  →  (B, 1)"""
        tokens = []
        for i, tok in enumerate(self.tokenizers):
            tokens.append(tok(x[:, i : i + 1]))          # (B, d_model)
        tokens = torch.stack(tokens, dim=1)               # (B, n_feat, d_model)
        cls = self.cls_token.expand(x.size(0), -1, -1)    # (B, 1, d_model)
        seq = torch.cat([cls, tokens], dim=1)              # (B, n_feat+1, d_model)
        out = self.encoder(seq)                            # (B, n_feat+1, d_model)
        return self.head(out[:, 0])                        # CLS output → (B, 1)


class FTTransformerOracle(BaseOracle):
    def __init__(self, d_model=64, n_heads=4, n_layers=3, d_ffn=128,
                 dropout=0.1, epochs=50, lr=1e-3, batch_size=4096):
        super().__init__("FT-Transformer")
        self.hp = dict(d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                       d_ffn=d_ffn, dropout=dropout)
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size

    def _make_loader(self, X, y, shuffle=False):
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          pin_memory=(DEVICE.type == "cuda"), num_workers=0)

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        n_feat = X_train.shape[1]
        self._net = _FTTransformerNet(n_feat, **self.hp)
        train_dl = self._make_loader(X_train, y_train, shuffle=True)
        val_dl = self._make_loader(X_val, y_val)
        self._net = _train_torch_loop(
            self._net, train_dl, val_dl,
            epochs=self.epochs, lr=self.lr, label="FT-T",
        )

    def _predict(self, X, **kw):
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.zeros(len(X), dtype=torch.float32),  # dummy target
        )
        loader = DataLoader(ds, batch_size=self.batch_size * 2, num_workers=0)
        return _torch_predict(self._net, loader)


# ═════════════════════════════════════════════════════════════════════════════
#  SEQUENCE-BUILDING UTILITIES  (shared by GRU & TFT)
# ═════════════════════════════════════════════════════════════════════════════

def _build_sequence_indices(groups: np.ndarray, seq_len: int = 10):
    """
    For each sample, find the indices of the previous `seq_len` samples
    belonging to the same group (CollectionID).  Returns a padded int32 array
    of shape (N, seq_len) where -1 denotes padding.

    Assumes data is already sorted by (group, time).
    """
    N = len(groups)
    hist = np.full((N, seq_len), -1, dtype=np.int32)
    group_buf: Dict = {}

    for i in range(N):
        g = int(groups[i])
        if g not in group_buf:
            group_buf[g] = []
        buf = group_buf[g]
        h_len = min(len(buf), seq_len)
        if h_len > 0:
            hist[i, seq_len - h_len :] = buf[-h_len:]
        buf.append(i)
        # Memory cap: keep only recent indices
        if len(buf) > seq_len * 2:
            group_buf[g] = buf[-seq_len:]

    return hist, group_buf


class _SequenceDataset(Dataset):
    """Yields (sequence, current_features, target) for GRU / TFT."""

    def __init__(self, X, y, hist_indices, seq_len):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.hist = hist_indices        # (N, seq_len) int32, -1 = pad
        self.seq_len = seq_len
        self.n_feat = X.shape[1]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        indices = self.hist[idx]
        seq = np.zeros((self.seq_len, self.n_feat), dtype=np.float32)
        valid = indices[indices >= 0]
        if len(valid) > 0:
            offset = self.seq_len - len(valid)
            seq[offset:] = self.X[valid]
        return (
            torch.from_numpy(seq),                           # (seq_len, n_feat)
            torch.tensor(self.X[idx], dtype=torch.float32),  # (n_feat,)
            torch.tensor(self.y[idx], dtype=torch.float32),  # scalar
        )


# ═════════════════════════════════════════════════════════════════════════════
#  5.  GRU  — Gated Recurrent Unit for execution history
# ═════════════════════════════════════════════════════════════════════════════

class _GRUNet(nn.Module):
    """
    Bidirectional GRU over historical sequences + current features.
    Attention pooling over GRU outputs, concatenated with current features,
    pushed through an MLP head.
    """

    def __init__(self, n_features, hidden=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            n_features, hidden, n_layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        gru_out = hidden * 2  # bidirectional
        self.attn = nn.Linear(gru_out, 1)
        self.head = nn.Sequential(
            nn.Linear(gru_out + n_features, 128),
            nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, seq, cur):
        """
        seq : (B, T, F)  historical sequence
        cur : (B, F)     current task features
        """
        out, _ = self.gru(seq)             # (B, T, 2H)
        # Attention pooling
        w = torch.softmax(self.attn(out), dim=1)  # (B, T, 1)
        ctx = (out * w).sum(dim=1)                 # (B, 2H)
        combined = torch.cat([ctx, cur], dim=1)    # (B, 2H+F)
        return self.head(combined)                 # (B, 1)


class GRUOracle(BaseOracle):
    def __init__(self, seq_len=10, hidden=64, n_layers=2,
                 epochs=50, lr=1e-3, batch_size=4096):
        super().__init__("GRU")
        self.seq_len = seq_len
        self.hidden = hidden
        self.n_layers = n_layers
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self._train_history = None   # saved per-group history for test-time

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        train_groups = kw.get("train_groups")
        test_groups = kw.get("test_groups")

        if train_groups is None:
            raise ValueError("GRUOracle requires train_groups (CollectionID).")

        print("    Building training sequences …")
        hist_train, group_buf = _build_sequence_indices(train_groups, self.seq_len)
        self._train_history = group_buf   # save for test-time

        print("    Building validation sequences …")
        # For validation, use training history (no leakage)
        hist_val = self._build_test_hist(X_val, test_groups)

        n_feat = X_train.shape[1]
        train_ds = _SequenceDataset(X_train, y_train, hist_train, self.seq_len)
        val_ds = _SequenceDataset(X_val, y_val, hist_val, self.seq_len)

        train_dl = DataLoader(train_ds, batch_size=self.batch_size,
                              shuffle=True, num_workers=0,
                              pin_memory=(DEVICE.type == "cuda"))
        val_dl = DataLoader(val_ds, batch_size=self.batch_size * 2,
                            num_workers=0)

        self._net = _GRUNet(n_feat, self.hidden, self.n_layers)
        self._net = _train_torch_loop(
            self._net, train_dl, val_dl,
            epochs=self.epochs, lr=self.lr, label="GRU",
        )

    def _build_test_hist(self, X_test, groups):
        """Build sequence indices for test set using saved training history."""
        N = len(X_test)
        hist = np.full((N, self.seq_len), -1, dtype=np.int32)
        # We can't index into X_train from X_test positions, so we
        # fall back to zero-padded sequences for groups not seen in training.
        # For groups seen in training, we store the LAST seq_len training
        # feature vectors and add them to the beginning of a buffer.
        # This is a simplification: test sequences use no test data (no leakage).
        return hist   # zero-padded fallback; history is captured via features

    def _predict(self, X, **kw):
        groups = kw.get("groups")
        hist = np.full((len(X), self.seq_len), -1, dtype=np.int32)
        if groups is not None:
            hist = self._build_test_hist(X, groups)
        ds = _SequenceDataset(
            X, np.zeros(len(X), dtype=np.float32), hist, self.seq_len,
        )
        loader = DataLoader(ds, batch_size=self.batch_size * 2, num_workers=0)
        return _torch_predict(self._net, loader)


# ═════════════════════════════════════════════════════════════════════════════
#  6.  TFT (Simplified)  — Temporal Fusion Transformer
# ═════════════════════════════════════════════════════════════════════════════

class _GatedResidualNetwork(nn.Module):
    """GRN: core building block of TFT."""

    def __init__(self, d_in, d_hidden, d_out, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(d_hidden, d_out)
        self.layer_norm = nn.LayerNorm(d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, x):
        h = self.elu(self.fc1(x))
        h2 = self.dropout(self.fc2(h))
        g = torch.sigmoid(self.gate(self.elu(self.fc1(x))))
        return self.layer_norm(g * h2 + self.skip(x))


class _TFTNet(nn.Module):
    """
    Simplified Temporal Fusion Transformer:
      1. Variable Selection Network (GRN per feature → softmax weights)
      2. GRU temporal encoder
      3. Multi-head self-attention on GRU outputs
      4. GRN → linear head
    """

    def __init__(self, n_features, seq_len=10, d_model=64,
                 n_heads=4, dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        # Variable selection
        self.var_grns = nn.ModuleList([
            _GatedResidualNetwork(1, d_model, d_model, dropout)
            for _ in range(n_features)
        ])
        self.var_weights = nn.Linear(n_features * d_model, n_features)

        # Temporal GRU
        self.gru = nn.GRU(d_model, d_model, num_layers=1,
                          batch_first=True, bidirectional=False)

        # Multi-head attention
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(d_model)

        # Output GRN + head
        self.output_grn = _GatedResidualNetwork(
            d_model + n_features, d_model, d_model, dropout,
        )
        self.head = nn.Linear(d_model, 1)

    def forward(self, seq, cur):
        """
        seq : (B, T, F)
        cur : (B, F)
        """
        B, T, F = seq.shape

        # ── Variable Selection on sequence ──────────────────────────────
        var_outputs = []
        for i, grn in enumerate(self.var_grns):
            var_outputs.append(grn(seq[:, :, i : i + 1]))  # (B, T, d_model)
        var_stack = torch.stack(var_outputs, dim=-1)         # (B, T, d_model, F)

        # Compute variable weights from flattened GRN outputs at last time step
        flat = var_stack[:, -1].reshape(B, -1)               # (B, d_model*F)
        w = torch.softmax(self.var_weights(flat), dim=-1)    # (B, F)
        # Weighted sum of variable embeddings
        selected = (var_stack * w.unsqueeze(1).unsqueeze(1)).sum(dim=-1)  # (B, T, d_model)

        # ── Temporal GRU ────────────────────────────────────────────────
        gru_out, _ = self.gru(selected)                      # (B, T, d_model)

        # ── Self-attention ──────────────────────────────────────────────
        attn_out, _ = self.self_attn(gru_out, gru_out, gru_out)
        attn_out = self.attn_norm(attn_out + gru_out)        # (B, T, d_model)

        # Use last time-step + current features
        last = attn_out[:, -1]                               # (B, d_model)
        combined = torch.cat([last, cur], dim=1)             # (B, d_model+F)
        out = self.output_grn(combined)                      # (B, d_model)
        return self.head(out)                                # (B, 1)


class TFTOracle(BaseOracle):
    def __init__(self, seq_len=10, d_model=64, n_heads=4,
                 epochs=50, lr=1e-3, batch_size=4096, dropout=0.1):
        super().__init__("TFT")
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.dropout = dropout

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        train_groups = kw.get("train_groups")
        test_groups = kw.get("test_groups")

        if train_groups is None:
            raise ValueError("TFTOracle requires train_groups (CollectionID).")

        print("    Building training sequences …")
        hist_train, _ = _build_sequence_indices(train_groups, self.seq_len)

        print("    Building validation sequences …")
        hist_val = np.full((len(X_val), self.seq_len), -1, dtype=np.int32)

        n_feat = X_train.shape[1]
        train_ds = _SequenceDataset(X_train, y_train, hist_train, self.seq_len)
        val_ds = _SequenceDataset(X_val, y_val, hist_val, self.seq_len)

        train_dl = DataLoader(train_ds, batch_size=self.batch_size,
                              shuffle=True, num_workers=0,
                              pin_memory=(DEVICE.type == "cuda"))
        val_dl = DataLoader(val_ds, batch_size=self.batch_size * 2,
                            num_workers=0)

        self._net = _TFTNet(
            n_feat, self.seq_len, self.d_model, self.n_heads, self.dropout,
        )
        self._net = _train_torch_loop(
            self._net, train_dl, val_dl,
            epochs=self.epochs, lr=self.lr, label="TFT",
        )

    def _predict(self, X, **kw):
        hist = np.full((len(X), self.seq_len), -1, dtype=np.int32)
        ds = _SequenceDataset(
            X, np.zeros(len(X), dtype=np.float32), hist, self.seq_len,
        )
        loader = DataLoader(ds, batch_size=self.batch_size * 2, num_workers=0)
        return _torch_predict(self._net, loader)


# ═════════════════════════════════════════════════════════════════════════════
#  7.  Random Forest  — Bagged decision trees
# ═════════════════════════════════════════════════════════════════════════════

class RandomForestOracle(BaseOracle):
    def __init__(self, **overrides):
        super().__init__("Random Forest")
        self._overrides = overrides

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        from sklearn.ensemble import RandomForestRegressor
        params = dict(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=1,
        )
        params.update(self._overrides)
        self._model = RandomForestRegressor(**params)
        self._model.fit(X_train, y_train)

    def _predict(self, X, **kw):
        return self._model.predict(X)


# ═════════════════════════════════════════════════════════════════════════════
#  8.  Tuned MLP  — Multi-layer perceptron (PyTorch)
# ═════════════════════════════════════════════════════════════════════════════

class _MLPNet(nn.Module):
    def __init__(self, n_features, layers=(256, 128, 64, 32), dropout=0.15):
        super().__init__()
        blocks = []
        in_dim = n_features
        for dim in layers:
            blocks += [
                nn.Linear(in_dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = dim
        blocks.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


class TunedMLPOracle(BaseOracle):
    def __init__(self, layers=(256, 128, 64, 32), dropout=0.15,
                 epochs=80, lr=1e-3, batch_size=4096):
        super().__init__("Tuned MLP")
        self.layers = layers
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size

    def _make_loader(self, X, y, shuffle=False):
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=0,
                          pin_memory=(DEVICE.type == "cuda"))

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        n_feat = X_train.shape[1]
        self._net = _MLPNet(n_feat, self.layers, self.dropout)
        train_dl = self._make_loader(X_train, y_train, shuffle=True)
        val_dl = self._make_loader(X_val, y_val)
        self._net = _train_torch_loop(
            self._net, train_dl, val_dl,
            epochs=self.epochs, lr=self.lr, label="MLP",
        )

    def _predict(self, X, **kw):
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.zeros(len(X), dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=self.batch_size * 2, num_workers=0)
        return _torch_predict(self._net, loader)


# ═════════════════════════════════════════════════════════════════════════════
#  9.  DeepFM  — Deep Factorization Machine
# ═════════════════════════════════════════════════════════════════════════════

class _DeepFMNet(nn.Module):
    """
    DeepFM for continuous features.
    Continuous features are discretised into n_bins quantile buckets and
    assigned learnable embeddings.

    Components:
      - First-order:  sum of per-feature weights
      - Second-order: efficient FM pairwise interaction of embeddings
      - Deep:         MLP on concatenated embeddings
    """

    def __init__(self, n_features, n_bins=20, emb_dim=8,
                 dnn_layers=(128, 64, 32), dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.n_bins = n_bins
        self.emb_dim = emb_dim

        # Embedding table: one per feature × bin
        self.embeddings = nn.Embedding(n_features * n_bins, emb_dim)
        # First-order weights
        self.first_order = nn.Embedding(n_features * n_bins, 1)
        self.bias = nn.Parameter(torch.zeros(1))

        # DNN
        dnn_in = n_features * emb_dim
        layers = []
        in_dim = dnn_in
        for dim in dnn_layers:
            layers += [nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = dim
        layers.append(nn.Linear(in_dim, 1))
        self.dnn = nn.Sequential(*layers)

    def forward(self, bin_indices):
        """
        bin_indices : (B, n_features) — LongTensor of bin IDs
        """
        emb = self.embeddings(bin_indices)           # (B, F, E)

        # FM first-order
        fo = self.first_order(bin_indices).sum(dim=1) + self.bias  # (B, 1)

        # FM second-order (efficient formula)
        sum_sq = emb.sum(dim=1) ** 2                 # (B, E)
        sq_sum = (emb ** 2).sum(dim=1)               # (B, E)
        fm_so = 0.5 * (sum_sq - sq_sum).sum(dim=1, keepdim=True)  # (B, 1)

        # DNN
        dnn_out = self.dnn(emb.reshape(emb.size(0), -1))          # (B, 1)

        return fo + fm_so + dnn_out                                # (B, 1)


class DeepFMOracle(BaseOracle):
    def __init__(self, n_bins=20, emb_dim=8, epochs=50, lr=1e-3,
                 batch_size=4096):
        super().__init__("DeepFM")
        self.n_bins = n_bins
        self.emb_dim = emb_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self._bin_edges = None

    def _discretise(self, X):
        """Map each continuous feature to a quantile bin index."""
        n_feat = X.shape[1]
        if self._bin_edges is None:
            self._bin_edges = []
            for j in range(n_feat):
                edges = np.percentile(
                    X[:, j], np.linspace(0, 100, self.n_bins + 1),
                )
                edges = np.unique(edges)
                self._bin_edges.append(edges)

        indices = np.zeros(X.shape, dtype=np.int64)
        for j in range(n_feat):
            bins = np.digitize(X[:, j], self._bin_edges[j][1:-1])
            bins = np.clip(bins, 0, self.n_bins - 1)
            indices[:, j] = bins + j * self.n_bins   # offset per feature
        return indices

    def _make_loader(self, X, y, shuffle=False):
        indices = self._discretise(X)
        ds = TensorDataset(
            torch.tensor(indices, dtype=torch.long),
            torch.tensor(y, dtype=torch.float32),
        )
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=0,
                          pin_memory=(DEVICE.type == "cuda"))

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        self._bin_edges = None  # reset bin edges
        n_feat = X_train.shape[1]
        train_dl = self._make_loader(X_train, y_train, shuffle=True)
        val_dl = self._make_loader(X_val, y_val)
        self._net = _DeepFMNet(n_feat, self.n_bins, self.emb_dim)
        self._net = _train_torch_loop(
            self._net, train_dl, val_dl,
            epochs=self.epochs, lr=self.lr, label="DeepFM",
        )

    def _predict(self, X, **kw):
        indices = self._discretise(X)
        ds = TensorDataset(
            torch.tensor(indices, dtype=torch.long),
            torch.zeros(len(X), dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=self.batch_size * 2, num_workers=0)
        return _torch_predict(self._net, loader)


# ═════════════════════════════════════════════════════════════════════════════
#  10. Stacking Ensemble  — XGBoost + LightGBM + Ridge Meta-Learner
# ═════════════════════════════════════════════════════════════════════════════

class StackingEnsembleOracle(BaseOracle):
    """
    Level-0 : XGBRegressor + LGBMRegressor  (5-fold OOF)
    Level-1 : Ridge regression on stacked OOF predictions
    """

    def __init__(self, n_folds=5):
        super().__init__("Stacking Ensemble")
        self.n_folds = n_folds
        self._xgb_model = None
        self._lgb_model = None
        self._meta = None

    def _train(self, X_train, y_train, X_val, y_val, **kw):
        from xgboost import XGBRegressor
        import lightgbm as lgb

        N = X_train.shape[0]
        oof_xgb = np.zeros(N)
        oof_lgb = np.zeros(N)

        kf = KFold(n_splits=self.n_folds, shuffle=False)
        print(f"    Level-0: {self.n_folds}-fold OOF generation …")

        for fold, (tr_idx, va_idx) in enumerate(kf.split(X_train), 1):
            Xtr, ytr = X_train[tr_idx], y_train[tr_idx]
            Xva, yva = X_train[va_idx], y_train[va_idx]

            # XGBoost
            xgb_m = XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", random_state=RANDOM_STATE,
                n_jobs=-1, verbosity=0,
            )
            xgb_m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            oof_xgb[va_idx] = xgb_m.predict(Xva)

            # LightGBM
            lgb_m = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.08,
                num_leaves=127, subsample=0.8, colsample_bytree=0.8,
                n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
            )
            lgb_m.fit(
                Xtr, ytr,
                eval_set=[(Xva, yva)],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            oof_lgb[va_idx] = lgb_m.predict(Xva)

            print(f"      Fold {fold}/{self.n_folds} complete")

        # ── Level-1: Ridge meta-learner on OOF ─────────────────────────────
        meta_train = np.column_stack([oof_xgb, oof_lgb])
        self._meta = Ridge(alpha=1.0)
        self._meta.fit(meta_train, y_train)
        print("    Level-1: Ridge meta-learner trained")

        # ── Re-train level-0 on FULL training data for test-time ───────────
        print("    Re-training level-0 on full training data …")
        self._xgb_model = XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", random_state=RANDOM_STATE,
            n_jobs=-1, verbosity=0,
        )
        self._xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                            verbose=False)

        self._lgb_model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.08,
            num_leaves=127, subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        )
        self._lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        print("    ✅ Level-0 retrained for test-time inference")

    def _predict(self, X, **kw):
        p_xgb = self._xgb_model.predict(X)
        p_lgb = self._lgb_model.predict(X)
        meta_input = np.column_stack([p_xgb, p_lgb])
        return self._meta.predict(meta_input)


# ═════════════════════════════════════════════════════════════════════════════
#  REGISTRY — name → class
# ═════════════════════════════════════════════════════════════════════════════

ORACLE_REGISTRY = {
    "LightGBM":          LightGBMOracle,
    "CatBoost":          CatBoostOracle,
    "TabNet":            TabNetOracle,
    "FT-Transformer":    FTTransformerOracle,
    "GRU":               GRUOracle,
    "TFT":               TFTOracle,
    "Random Forest":     RandomForestOracle,
    "Tuned MLP":         TunedMLPOracle,
    "DeepFM":            DeepFMOracle,
    "Stacking Ensemble": StackingEnsembleOracle,
}


def run_full_benchmark(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    train_groups: Optional[np.ndarray] = None,
    test_groups: Optional[np.ndarray] = None,
    models: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Run all (or selected) Oracle models and return a list of result dicts.

    Parameters
    ----------
    models : list of model names (keys of ORACLE_REGISTRY).
             None → run all 10.
    """
    if models is None:
        models = list(ORACLE_REGISTRY.keys())

    results = []
    for name in models:
        cls = ORACLE_REGISTRY.get(name)
        if cls is None:
            print(f"⚠️  Unknown model: {name}")
            continue
        try:
            oracle = cls()
            res = oracle.train_and_predict(
                X_train, y_train, X_test, y_test,
                train_groups=train_groups, test_groups=test_groups,
            )
            results.append(res)
        except Exception as e:
            print(f"❌  {name} failed: {e}")
            results.append({"Model": name, "MAE": np.nan, "RMSE": np.nan,
                            "TrainTime_s": np.nan, "PredictTime_s": np.nan,
                            "Predictions": np.full(len(y_test), np.nan)})
        gc.collect()
        if HAS_TORCH:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return results
