"""
Fallback variant (Scenario 9): augment (not replace) the field encoder's input
with the 4 raw node_vals channels, alongside the existing scalar J(t). Code-
only experiment, not written into the paper.
"""
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, ".")

from models.flowsense_field import make_quadrature_grid, rbf_interpolate, triple_integral_objective
import phase2_experiments.run_problem3_classification_repro as base

NODE_POS_4 = base.NODE_POS_4
GRID, CELL_VOL = make_quadrature_grid()
GRID_T = torch.tensor(GRID)


class AugmentedFlowSenseEncoder(nn.Module):
    def __init__(self, n_other_features, hidden=64):
        super().__init__()
        self.u_target = nn.Parameter(torch.zeros(GRID_T.shape[0]))
        self.weight = nn.Parameter(torch.ones(GRID_T.shape[0]))
        self.gru = nn.GRU(1 + 4 + n_other_features, hidden, num_layers=2, batch_first=True)

    def forward(self, x):
        node_vals = torch.stack([
            x[..., 4], x[..., 5], x[..., 6],
            x[..., 0] - (x[..., 4] + x[..., 5] + x[..., 6]),
        ], dim=-1)  # (..., 4)
        u = rbf_interpolate(node_vals, NODE_POS_4, GRID_T, sigma=1.5)
        J = triple_integral_objective(u, self.u_target.expand_as(u),
                                       torch.abs(self.weight).expand_as(u), CELL_VOL)
        other_feats = torch.cat([x[..., 1:4], x[..., 7:]], dim=-1)
        seq = torch.cat([J.unsqueeze(-1), node_vals, other_feats], dim=-1)
        out, _ = self.gru(seq)
        return out[:, -1, :]


class AugmentedFlowSenseClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AugmentedFlowSenseEncoder(n_other_features=6)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)


if __name__ == "__main__":
    df = pd.read_parquet("data/phase2_hybrid/online_processed/uci_ihepc_5min.parquet")
    day = df.index.date
    df = df.reset_index(drop=True)
    gap = df["Global_active_power"].values.astype(np.float64)
    sm1 = df["Sub_metering_1"].values.astype(np.float64)
    sm2 = df["Sub_metering_2"].values.astype(np.float64)
    sm3 = df["Sub_metering_3"].values.astype(np.float64)
    ma3 = pd.Series(gap).rolling(3, min_periods=1).mean().values
    accel = np.diff(ma3, n=2, prepend=[ma3[0], ma3[0]])
    ssum = sm1 + sm2 + sm3 + 1e-8
    p1, p2, p3 = sm1 / ssum, sm2 / ssum, sm3 / ssum
    day_df = pd.DataFrame({"day": day, "accel": accel, "p1": p1, "p2": p2, "p3": p3})
    day_mean = day_df.groupby("day")[["p1", "p2", "p3"]].transform("mean")
    ratio_dev = (day_df[["p1", "p2", "p3"]] - day_mean).abs().sum(axis=1).values
    accel_pctl = day_df.groupby("day")["accel"].rank(pct=True).values
    ratio_pctl = pd.Series(ratio_dev).groupby(day_df["day"]).rank(pct=True).values
    new_label = ((accel_pctl > 0.60) & (ratio_pctl > 0.60)).astype(np.float32)
    df["label_nonlinear"] = new_label

    def make_windows(sub_df):
        feat = sub_df[base.FEATURE_COLS].values.astype(np.float32)
        target = sub_df["label_nonlinear"].values.astype(np.float32)
        X, y = [], []
        for i in range(base.WINDOW, len(sub_df)):
            X.append(feat[i - base.WINDOW:i])
            y.append(target[i])
        return np.array(X), np.array(y)

    splits_new = {}
    for name in ["train", "val", "test"]:
        sub = df[df["split"] == name]
        splits_new[name] = make_windows(sub)

    base.splits = splits_new
    torch.manual_seed(42)
    np.random.seed(42)
    model = AugmentedFlowSenseClassifier()
    res = base.train_torch_model(model, epochs=15, lr=1e-3)
    with open("phase3_results/problem3b_scenario9_augmented_raw.json", "w") as f:
        json.dump(res, f, indent=2)
    print("augmented:", {k: v for k, v in res.items() if k != "confusion_matrix"})
