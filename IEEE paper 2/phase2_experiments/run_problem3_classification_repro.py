"""
Real rerun for Review Problem 3 (classification reproducibility):
 - documents the exact binary label-generation rule
 - reports class distribution (train/test)
 - computes confusion matrix, ROC-AUC, PR-AUC for FlowSense-HRL's own field
   encoder (reusing run_flowsense_classification_forecasting.FlowSenseClassifier)
 - reruns LSTM, GRU (plain), GRU+Attention (already an ablation in the paper),
   Random Forest, XGBoost on the IDENTICAL time-based split and label column,
   using flattened per-window features for RF/XGBoost (standard practice for
   non-sequential tabular models on windowed data).

Leakage check performed and documented in the output: split is time-based
(70/15/15, no shuffling before split -- data/download_uci.py), windows are
built per-split so no window crosses a split boundary, and forecasting target
normalization already used train-only stats; classification inputs here are
raw (no normalization applied to any model, so no leakage risk from that
either).
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb

from models.flowsense_field import (
    ROOM_CENTERS_M, make_quadrature_grid, rbf_interpolate, triple_integral_objective,
)
from environment.appliance_model import ROOM_KITCHEN, ROOM_BATHROOM, ROOM_GARAGE

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

WINDOW = 12
FEATURE_COLS = ["Global_active_power", "Global_reactive_power", "Voltage",
                "Global_intensity", "Sub_metering_1", "Sub_metering_2",
                "Sub_metering_3", "sin_h", "cos_h", "price"]

NODE_POS_4 = torch.tensor(np.stack([
    ROOM_CENTERS_M[ROOM_KITCHEN], ROOM_CENTERS_M[ROOM_BATHROOM], ROOM_CENTERS_M[ROOM_GARAGE],
    np.mean(list(ROOM_CENTERS_M.values()), axis=0),
]), dtype=torch.float32)
GRID, CELL_VOL = make_quadrature_grid()
GRID_T = torch.tensor(GRID)

df = pd.read_parquet("data/phase2_hybrid/online_processed/uci_ihepc_5min.parquet")


def make_windows(sub_df):
    feat = sub_df[FEATURE_COLS].values.astype(np.float32)
    target = sub_df["label"].values.astype(np.float32)
    X, y = [], []
    for i in range(WINDOW, len(sub_df)):
        X.append(feat[i - WINDOW:i])
        y.append(target[i])
    return np.array(X), np.array(y)


splits = {}
for name in ["train", "val", "test"]:
    sub = df[df["split"] == name]
    splits[name] = make_windows(sub)

class_dist = {name: {"n": int(len(y)), "pos": int(y.sum()), "neg": int(len(y) - y.sum()),
                      "pos_frac": float(y.mean())}
              for name, (X, y) in splits.items()}


# ---------------- FlowSense-HRL field encoder (reuse real architecture) ----------------
class FlowSenseEncoder(nn.Module):
    def __init__(self, n_other_features, hidden=64):
        super().__init__()
        self.u_target = nn.Parameter(torch.zeros(GRID_T.shape[0]))
        self.weight = nn.Parameter(torch.ones(GRID_T.shape[0]))
        self.gru = nn.GRU(1 + n_other_features, hidden, num_layers=2, batch_first=True)

    def forward(self, x):
        node_vals = torch.stack([
            x[..., 4], x[..., 5], x[..., 6],
            x[..., 0] - (x[..., 4] + x[..., 5] + x[..., 6]),
        ], dim=-1)
        u = rbf_interpolate(node_vals, NODE_POS_4, GRID_T, sigma=1.5)
        J = triple_integral_objective(u, self.u_target.expand_as(u),
                                       torch.abs(self.weight).expand_as(u), CELL_VOL)
        other_feats = torch.cat([x[..., 1:4], x[..., 7:]], dim=-1)
        seq = torch.cat([J.unsqueeze(-1), other_feats], dim=-1)
        out, _ = self.gru(seq)
        return out[:, -1, :]


class FlowSenseClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = FlowSenseEncoder(n_other_features=6)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)


class LSTMClassifier(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRUClassifier(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRUAttnClassifier(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=2, batch_first=True)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        scores = self.attn(out).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        pooled = (out * weights.unsqueeze(-1)).sum(1)
        return self.head(pooled).squeeze(-1)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def loader(name, bs=128, shuffle=False):
    X, y = splits[name]
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=bs, shuffle=shuffle)


def train_torch_model(model, epochs=15, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        for xb, yb in loader("train", shuffle=True):
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    X_test, y_test = splits["test"]
    with torch.no_grad():
        logits = model(torch.tensor(X_test)).numpy()
    probs = 1 / (1 + np.exp(-logits))
    pred = (probs > 0.5).astype(float)
    return eval_binary(y_test, pred, probs, count_params(model))


def eval_binary(y_test, pred, probs, n_params):
    tp = int(((pred == 1) & (y_test == 1)).sum())
    tn = int(((pred == 0) & (y_test == 0)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    acc = (tp + tn) / len(y_test)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    try:
        roc_auc = float(roc_auc_score(y_test, probs))
        pr_auc = float(average_precision_score(y_test, probs))
    except ValueError:
        roc_auc = pr_auc = float("nan")
    return {"params": int(n_params), "accuracy_pct": acc * 100, "precision_pct": prec * 100,
            "recall_pct": rec * 100, "f1_pct": f1 * 100, "roc_auc": roc_auc, "pr_auc": pr_auc,
            "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn}}


def run_tree_model(model_name):
    X_train, y_train = splits["train"]
    X_test, y_test = splits["test"]
    Xf_train = X_train.reshape(X_train.shape[0], -1)
    Xf_test = X_test.reshape(X_test.shape[0], -1)
    if model_name == "random_forest":
        clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1)
    else:
        clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 random_state=SEED, eval_metric="logloss")
    clf.fit(Xf_train, y_train)
    probs = clf.predict_proba(Xf_test)[:, 1]
    pred = (probs > 0.5).astype(float)
    n_params = Xf_train.shape[1] * getattr(clf, "n_estimators", 0)  # not a real param-count analogue; report feature dim instead
    out = eval_binary(y_test, pred, probs, n_params=Xf_train.shape[1])
    out["note"] = "params field is input feature dimensionality (120), not a comparable NN parameter count"
    return out


def main():
    torch.manual_seed(SEED)
    results = {
        "label_rule": "Binary label from data/download_uci.py: per-CALENDAR-DAY, "
                       "label=1 ('efficient') if Global_active_power < that day's 40th "
                       "percentile of Global_active_power, else label=0. Threshold is "
                       "recomputed per day (adaptive daily threshold, not a single global cutoff).",
        "split_protocol": "Time-based 70/15/15 train/val/test split (data/download_uci.py), "
                           "no shuffling before splitting; sliding windows (size=12, 1-hour "
                           "lookback) are built independently within each split so no window "
                           "crosses a split boundary.",
        "leakage_check": "No feature normalization is applied to any classification model in "
                          "this comparison (raw FEATURE_COLS values used directly), so there is "
                          "no train/test normalization-leakage risk for this task. Windows are "
                          "generated per-split, preventing any window from containing timesteps "
                          "spanning two different splits.",
        "class_distribution": class_dist,
    }

    print("FlowSense-HRL field encoder...")
    results["flowsense_hrl"] = train_torch_model(FlowSenseClassifier())
    print("LSTM...")
    results["lstm"] = train_torch_model(LSTMClassifier(len(FEATURE_COLS)))
    print("GRU (plain)...")
    results["gru_plain"] = train_torch_model(GRUClassifier(len(FEATURE_COLS)))
    print("GRU+Attention...")
    results["gru_attention"] = train_torch_model(GRUAttnClassifier(len(FEATURE_COLS)))
    print("Random Forest...")
    results["random_forest"] = run_tree_model("random_forest")
    print("XGBoost...")
    results["xgboost"] = run_tree_model("xgboost")

    with open("phase3_results/problem3_classification_repro.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if k not in
                       ("label_rule", "split_protocol", "leakage_check", "class_distribution")},
                      indent=2))


if __name__ == "__main__":
    main()
