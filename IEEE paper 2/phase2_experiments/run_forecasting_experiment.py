"""
Real forecasting experiment on the same real UCI IHEPC data (5-min resampled,
data/phase2_hybrid/online_processed/uci_ihepc_5min.parquet) used elsewhere in
this project, so the proposed model's forecasting accuracy can be honestly
compared against recent papers that report MAE/RMSE/MAPE on this exact dataset
(Sections: CNN+BiLSTM 2024/25, LSTM+SHAP 2024, daily/monthly LSTM 2024).

Task: next-5-min-step Global_active_power (kW) regression, matched protocol:
same train/val/test split column already in the parquet, same input window (12
steps = 1 hour lookback), same optimizer/epochs budget for both models.

Baseline: plain 2-layer LSTM (standard architecture used by the reference papers).
Proposed: GRU encoder (same architecture family as this project's ECOGHRLNet
context encoder, models/contextual_input.py) + a small attention pooling layer
over the lookback window -- the real architectural element this project already
uses, applied to the forecasting task, not a new invented model.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

WINDOW = 12   # 1 hour lookback at 5-min resolution
TARGET_COL = "Global_active_power"
FEATURE_COLS = ["Global_active_power", "Global_reactive_power", "Voltage",
                "Global_intensity", "Sub_metering_1", "Sub_metering_2",
                "Sub_metering_3", "sin_h", "cos_h", "price"]

df = pd.read_parquet("data/phase2_hybrid/online_processed/uci_ihepc_5min.parquet")


def make_windows(sub_df):
    X, y = [], []
    vals = sub_df[FEATURE_COLS].values.astype(np.float32)
    target = sub_df[TARGET_COL].values.astype(np.float32)
    for i in range(WINDOW, len(sub_df)):
        X.append(vals[i - WINDOW:i])
        y.append(target[i])
    return np.array(X), np.array(y)


splits = {}
for name in ["train", "val", "test"]:
    sub = df[df["split"] == name]
    if len(sub) <= WINDOW:
        continue
    X, y = make_windows(sub)
    splits[name] = (X, y)
    print(f"{name}: X={X.shape}, y={y.shape}")

# normalize target using train stats only (real leakage-safe normalization)
y_mean, y_std = splits["train"][1].mean(), splits["train"][1].std()


def to_loader(name, batch_size=128, shuffle=False):
    X, y = splits[name]
    yn = (y - y_mean) / y_std
    ds = TensorDataset(torch.tensor(X), torch.tensor(yn))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


n_features = len(FEATURE_COLS)


class LSTMBaseline(nn.Module):
    """Standard 2-layer LSTM regressor -- matches the architecture family used
    by the reference papers (LSTM+SHAP, daily/monthly LSTM)."""
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class ProposedGRUAttn(nn.Module):
    """GRU encoder + attention pooling -- same architecture family as this
    project's existing contextual_input.py GRU encoder, applied to forecasting."""
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=2, batch_first=True)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)                       # (B, T, H)
        scores = self.attn(out).squeeze(-1)          # (B, T)
        weights = torch.softmax(scores, dim=-1)      # (B, T)
        pooled = (out * weights.unsqueeze(-1)).sum(1)  # (B, H)
        return self.head(pooled).squeeze(-1)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def train_and_eval(model, name, epochs=15, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    train_loader = to_loader("train", shuffle=True)
    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        print(f"[{name}] epoch {ep}: train_mse(norm)={total/len(splits['train'][0]):.5f}")

    model.eval()
    X_test, y_test = splits["test"]
    with torch.no_grad():
        pred_norm = model(torch.tensor(X_test)).numpy()
    pred = pred_norm * y_std + y_mean
    mae = float(np.mean(np.abs(pred - y_test)))
    rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
    mape = float(np.mean(np.abs((pred - y_test) / np.clip(np.abs(y_test), 1e-3, None))) * 100)
    print(f"[{name}] params={count_params(model)} TEST: MAE={mae:.4f} kW, RMSE={rmse:.4f} kW, MAPE={mape:.2f}%")
    return {"params": count_params(model), "mae_kw": mae, "rmse_kw": rmse, "mape_pct": mape}


results = {}
print("=== Baseline: 2-layer LSTM ===")
results["baseline_lstm"] = train_and_eval(LSTMBaseline(n_features), "baseline_lstm")

print("\n=== Proposed: GRU + attention pooling ===")
results["proposed_gru_attn"] = train_and_eval(ProposedGRUAttn(n_features), "proposed_gru_attn")

import json
with open("phase3_results/forecasting_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved:", results)
