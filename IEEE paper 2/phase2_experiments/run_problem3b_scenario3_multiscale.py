"""
Scenario 3: multi-scale RBF kernel widths for FlowSenseEncoder, tested on the
nonlinear-task label. Uses sigma in {0.75, 1.5, 3.0} in parallel (3 separate
RBF interpolations of the SAME base 4 node values -- no derived accel/ratio
channels, since Scenario 1+2 showed those do not help and "both" hurts),
concatenating the resulting J(t) scalars (one per scale) into the GRU input
instead of a single J(t). This changes the mechanism (receptive-field width),
not the input features, per the diagnosed next step when feature augmentation
alone is insufficient.

Does not touch models/flowsense_field.py or the RL control-task path --
isolated to this script.
"""
import json
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

WINDOW = 12
FEATURE_COLS = ["Global_active_power", "Global_reactive_power", "Voltage",
                "Global_intensity", "Sub_metering_1", "Sub_metering_2",
                "Sub_metering_3", "sin_h", "cos_h", "price"]

import pandas as pd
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
    feat = sub_df[FEATURE_COLS].values.astype(np.float32)
    target = sub_df["label_nonlinear"].values.astype(np.float32)
    X, y = [], []
    for i in range(WINDOW, len(sub_df)):
        X.append(feat[i - WINDOW:i])
        y.append(target[i])
    return np.array(X), np.array(y)


splits_new = {}
for name in ["train", "val", "test"]:
    sub = df[df["split"] == name]
    splits_new[name] = make_windows(sub)

from models.flowsense_field import rbf_interpolate, triple_integral_objective, make_quadrature_grid
from phase2_experiments.run_problem3_classification_repro import NODE_POS_4, eval_binary, count_params

GRID, CELL_VOL = make_quadrature_grid()
GRID_T = torch.tensor(GRID)


class FlowSenseEncoderMultiScale(nn.Module):
    def __init__(self, n_other_features, sigmas=(0.75, 1.5, 3.0), hidden=64):
        super().__init__()
        self.sigmas = sigmas
        self.u_target = nn.Parameter(torch.zeros(GRID_T.shape[0]))
        self.weight = nn.Parameter(torch.ones(GRID_T.shape[0]))
        self.gru = nn.GRU(len(sigmas) + n_other_features, hidden, num_layers=2, batch_first=True)

    def forward(self, x):
        node_vals = torch.stack([
            x[..., 4], x[..., 5], x[..., 6],
            x[..., 0] - (x[..., 4] + x[..., 5] + x[..., 6]),
        ], dim=-1)
        Js = []
        for sigma in self.sigmas:
            u = rbf_interpolate(node_vals, NODE_POS_4, GRID_T, sigma=sigma)
            J = triple_integral_objective(u, self.u_target.expand_as(u),
                                           torch.abs(self.weight).expand_as(u), CELL_VOL)
            Js.append(J.unsqueeze(-1))
        other_feats = torch.cat([x[..., 1:4], x[..., 7:]], dim=-1)
        seq = torch.cat(Js + [other_feats], dim=-1)
        out, _ = self.gru(seq)
        return out[:, -1, :]


class FlowSenseClassifierMultiScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = FlowSenseEncoderMultiScale(n_other_features=6)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)


def loader(name, bs=128, shuffle=False):
    X, y = splits_new[name]
    from torch.utils.data import DataLoader, TensorDataset
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=bs, shuffle=shuffle)


def train_and_eval(epochs=15, lr=1e-3):
    torch.manual_seed(SEED)
    model = FlowSenseClassifierMultiScale()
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
    X_test, y_test = splits_new["test"]
    with torch.no_grad():
        logits = model(torch.tensor(X_test)).numpy()
    probs = 1 / (1 + np.exp(-logits))
    pred = (probs > 0.5).astype(float)
    return eval_binary(y_test, pred, probs, count_params(model))


if __name__ == "__main__":
    print("Training multi-scale RBF variant (sigmas=0.75,1.5,3.0) on nonlinear task...")
    res = train_and_eval()
    print(res)
    with open("phase3_results/problem3b_scenario3_multiscale.json", "w") as f:
        json.dump({"variant": "multiscale_rbf_sigmas_0.75_1.5_3.0", "result": res,
                   "reference_patchtst_roc_auc": 0.7716,
                   "reference_base_flowsense_roc_auc": 0.7615070322146708}, f, indent=2)
    print("saved phase3_results/problem3b_scenario3_multiscale.json")
