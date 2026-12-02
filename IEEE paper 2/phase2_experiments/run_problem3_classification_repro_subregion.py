"""
Sub-region (partitioned) integration variant of FlowSenseEncoder, code-only
experiment (not written into the paper). Diagnosed bottleneck: the field
encoder in run_problem3_classification_repro.py collapses the RBF-interpolated
field into ONE global scalar J(t) per timestep via triple_integral_objective()
before any temporal modeling -- a real representational-capacity gap relative
to PatchTST-lite, which retains 32-dim per-channel per-patch resolution.

Fix tried here: partition the SAME quadrature grid (same RBF field, same
weights, same math) into K spatial sub-regions along the x-axis and compute a
SEPARATE partial integral per sub-region, producing a K-dim vector J_vec(t)
instead of a scalar. This is a literal generalization of the existing
triple_integral_objective() operator (sum over a subset of cells instead of
all cells) -- not a borrowed attention mechanism.

Reuses rbf_interpolate, splits, train_torch_model, eval_binary, count_params
from the base script unmodified. Only FlowSenseEncoder is replaced.
"""
import sys
import json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")

from models.flowsense_field import ROOM_CENTERS_M, make_quadrature_grid, rbf_interpolate
from environment.appliance_model import ROOM_KITCHEN, ROOM_BATHROOM, ROOM_GARAGE
import phase2_experiments.run_problem3_classification_repro as base

NODE_POS_4 = base.NODE_POS_4
GRID, CELL_VOL = make_quadrature_grid()
GRID_T = torch.tensor(GRID)


def make_region_masks(grid: np.ndarray, k: int):
    """Partition grid cells into k equal-count bins along the x-axis (grid[:,0]),
    using the SAME quadrature grid used everywhere else in this codebase.
    Returns a list of k boolean numpy masks over the grid's M cells."""
    x = grid[:, 0]
    order = np.argsort(x)
    bins = np.array_split(order, k)
    masks = []
    for b in bins:
        m = np.zeros(grid.shape[0], dtype=bool)
        m[b] = True
        masks.append(m)
    return masks


class SubRegionFlowSenseEncoder(nn.Module):
    def __init__(self, n_other_features, k_regions=4, hidden=64):
        super().__init__()
        self.k = k_regions
        self.u_target = nn.Parameter(torch.zeros(GRID_T.shape[0]))
        self.weight = nn.Parameter(torch.ones(GRID_T.shape[0]))
        masks = make_region_masks(GRID, k_regions)
        # store as a (k, M) boolean buffer for vectorized partial sums
        mask_tensor = torch.tensor(np.stack(masks), dtype=torch.float32)  # (k, M)
        self.register_buffer("region_mask", mask_tensor)
        self.gru = nn.GRU(k_regions + n_other_features, hidden, num_layers=2, batch_first=True)

    def forward(self, x):
        node_vals = torch.stack([
            x[..., 4], x[..., 5], x[..., 6],
            x[..., 0] - (x[..., 4] + x[..., 5] + x[..., 6]),
        ], dim=-1)
        u = rbf_interpolate(node_vals, NODE_POS_4, GRID_T, sigma=1.5)  # (..., M)
        w = torch.abs(self.weight).expand_as(u)
        ut = self.u_target.expand_as(u)
        sq_err = w * (u - ut) ** 2  # (..., M)
        # partial integral per region: sum over the region's cells * cell_vol
        # region_mask: (k, M) ; sq_err: (..., M) -> J_vec: (..., k)
        J_vec = torch.einsum("km,...m->...k", self.region_mask, sq_err) * CELL_VOL
        other_feats = torch.cat([x[..., 1:4], x[..., 7:]], dim=-1)
        seq = torch.cat([J_vec, other_feats], dim=-1)
        out, _ = self.gru(seq)
        return out[:, -1, :]


class SubRegionFlowSenseClassifier(nn.Module):
    def __init__(self, k_regions=4):
        super().__init__()
        self.enc = SubRegionFlowSenseEncoder(n_other_features=6, k_regions=k_regions)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)


def run_variant(k_regions, label_splits, out_path, epochs=15, lr=1e-3, seed=42):
    base.splits = label_splits
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SubRegionFlowSenseClassifier(k_regions=k_regions)
    res = base.train_torch_model(model, epochs=epochs, lr=lr)
    res["k_regions"] = k_regions
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"k={k_regions}:", {kk: vv for kk, vv in res.items() if kk != "confusion_matrix"})
    return res


if __name__ == "__main__":
    # build the SAME nonlinear label as run_problem3b_nonlinear_task.py (not re-derived independently)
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

    print("Running K=4 sub-region variant...")
    run_variant(4, splits_new, "phase3_results/problem3b_scenario7_subregion_k4.json")
