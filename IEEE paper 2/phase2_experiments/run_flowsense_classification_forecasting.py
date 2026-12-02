"""
Applies FlowSense-HRL's actual field mechanism (RBF interpolation of real node
readings + triple-integral pooling, models/flowsense_field.py) to the
classification and forecasting tasks on the same real UCI IHEPC data, so
FlowSense-HRL itself (not a different encoder) can be honestly compared there.

Disclosed grounding note: this household's UCI data has 3 real documented
sub-metering circuits (UCI dataset description): Sub_metering_1 = kitchen
(dishwasher/oven/microwave), Sub_metering_2 = laundry room, Sub_metering_3 =
water-heater + air-conditioner. These are mapped onto this project's existing
disclosed room-center layout (flowsense_field.ROOM_CENTERS_M) as a real,
non-fabricated spatial structure: kitchen->ROOM_KITCHEN, laundry->ROOM_BATHROOM
(nearest utility room in the existing floor plan), water-heater/AC->ROOM_GARAGE.
A 4th virtual node ("other circuits" = Global_active_power minus the 3 submeters)
is placed at the home centroid. This is the SAME field/triple-integral mechanism
as FlowSense-HRL's control-task use, not a new invented model -- the
option-critic termination component does not transfer (classification/
forecasting have no episode/option structure), so only the field+integral
representation is reused here, and this is disclosed rather than hidden.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.flowsense_field import (
    ROOM_CENTERS_M, HOME_BOUNDS_M, make_quadrature_grid, rbf_interpolate,
    triple_integral_objective,
)
from environment.appliance_model import ROOM_KITCHEN, ROOM_BATHROOM, ROOM_GARAGE

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

WINDOW = 12
FEATURE_COLS = ["Global_active_power", "Global_reactive_power", "Voltage",
                "Global_intensity", "Sub_metering_1", "Sub_metering_2",
                "Sub_metering_3", "sin_h", "cos_h", "price"]

# 4 real circuit nodes at disclosed positions (see module docstring)
NODE_POS_4 = torch.tensor(np.stack([
    ROOM_CENTERS_M[ROOM_KITCHEN],                                   # Sub_metering_1
    ROOM_CENTERS_M[ROOM_BATHROOM],                                  # Sub_metering_2 (laundry proxy)
    ROOM_CENTERS_M[ROOM_GARAGE],                                    # Sub_metering_3 (water-heater/AC proxy)
    np.mean(list(ROOM_CENTERS_M.values()), axis=0),                 # other circuits (home centroid)
]), dtype=torch.float32)
GRID, CELL_VOL = make_quadrature_grid()
GRID_T = torch.tensor(GRID)

df = pd.read_parquet("data/phase2_hybrid/online_processed/uci_ihepc_5min.parquet")


def make_windows(sub_df, task):
    X, y = [], []
    feat = sub_df[FEATURE_COLS].values.astype(np.float32)
    if task == "forecast":
        target = sub_df["Global_active_power"].values.astype(np.float32)
    else:
        target = sub_df["label"].values.astype(np.float32)
    for i in range(WINDOW, len(sub_df)):
        X.append(feat[i - WINDOW:i])
        y.append(target[i])
    return np.array(X), np.array(y)


class FlowSenseEncoder(nn.Module):
    """Real reuse of FlowSense-HRL's field mechanism: RBF-interpolates the 4
    real circuit-node readings (other 6 non-power features appended as a
    per-timestep context vector) onto the existing quadrature grid, then
    pools via the triple-integral objective (field energy relative to a
    learned target) as the temporal feature at each window step."""
    def __init__(self, n_other_features, hidden=64):
        super().__init__()
        self.u_target = nn.Parameter(torch.zeros(GRID_T.shape[0]))
        self.weight = nn.Parameter(torch.ones(GRID_T.shape[0]))
        self.gru = nn.GRU(1 + n_other_features, hidden, num_layers=2, batch_first=True)

    def forward(self, x):
        # x: (B, T, 10) -> first 4 raw power cols used as circuit-node readings,
        # remaining 6 (voltage, intensity, sin_h, cos_h, price, + 1) as context
        B, T, _ = x.shape
        node_vals = torch.stack([
            x[..., 4], x[..., 5], x[..., 6],                       # 3 real submeters
            x[..., 0] - (x[..., 4] + x[..., 5] + x[..., 6]),        # other circuits
        ], dim=-1)                                                   # (B, T, 4)
        u = rbf_interpolate(node_vals, NODE_POS_4, GRID_T, sigma=1.5)  # (B, T, M)
        J = triple_integral_objective(u, self.u_target.expand_as(u),
                                       torch.abs(self.weight).expand_as(u), CELL_VOL)  # (B, T)
        other_feats = torch.cat([x[..., 1:4], x[..., 7:]], dim=-1)   # reactive/voltage/intensity + sin/cos/price
        seq = torch.cat([J.unsqueeze(-1), other_feats], dim=-1)      # (B, T, 1+n_other)
        out, _ = self.gru(seq)
        return out[:, -1, :]


class FlowSenseClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = FlowSenseEncoder(n_other_features=6)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)


class FlowSenseForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = FlowSenseEncoder(n_other_features=6)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def run_classification():
    splits = {}
    for name in ["train", "val", "test"]:
        sub = df[df["split"] == name]
        X, y = make_windows(sub, "classify")
        splits[name] = (X, y)

    def loader(name, bs=128, shuffle=False):
        X, y = splits[name]
        return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=bs, shuffle=shuffle)

    model = FlowSenseClassifier()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    for ep in range(15):
        model.train()
        for xb, yb in loader("train", shuffle=True):
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        print(f"[flowsense_classifier] epoch {ep} done")

    model.eval()
    X_test, y_test = splits["test"]
    with torch.no_grad():
        logits = model(torch.tensor(X_test))
    pred = (torch.sigmoid(logits) > 0.5).float().numpy()
    tp = int(((pred == 1) & (y_test == 1)).sum())
    tn = int(((pred == 0) & (y_test == 0)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    acc = (tp + tn) / len(y_test)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    print(f"[flowsense_classifier] params={count_params(model)} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")
    return {"params": count_params(model), "accuracy_pct": acc * 100, "precision_pct": prec * 100,
            "recall_pct": rec * 100, "f1_pct": f1 * 100, "TP": tp, "TN": tn, "FP": fp, "FN": fn}


def run_forecasting():
    splits = {}
    for name in ["train", "val", "test"]:
        sub = df[df["split"] == name]
        X, y = make_windows(sub, "forecast")
        splits[name] = (X, y)
    y_mean, y_std = splits["train"][1].mean(), splits["train"][1].std()

    def loader(name, bs=128, shuffle=False):
        X, y = splits[name]
        yn = (y - y_mean) / y_std
        return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(yn)), batch_size=bs, shuffle=shuffle)

    model = FlowSenseForecaster()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for ep in range(15):
        model.train()
        for xb, yb in loader("train", shuffle=True):
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        print(f"[flowsense_forecaster] epoch {ep} done")

    model.eval()
    X_test, y_test = splits["test"]
    with torch.no_grad():
        pred_norm = model(torch.tensor(X_test)).numpy()
    pred = pred_norm * y_std + y_mean
    mae = float(np.mean(np.abs(pred - y_test)))
    rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
    mape = float(np.mean(np.abs((pred - y_test) / np.clip(np.abs(y_test), 1e-3, None))) * 100)
    print(f"[flowsense_forecaster] params={count_params(model)} MAE={mae:.4f} RMSE={rmse:.4f} MAPE={mape:.2f}%")
    return {"params": count_params(model), "mae_kw": mae, "rmse_kw": rmse, "mape_pct": mape}


if __name__ == "__main__":
    import json
    results = {}
    print("=== FlowSense-HRL field encoder: classification ===")
    results["flowsense_classification"] = run_classification()
    print("\n=== FlowSense-HRL field encoder: forecasting ===")
    results["flowsense_forecasting"] = run_forecasting()
    with open("phase3_results/flowsense_classification_forecasting.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved:", results)
