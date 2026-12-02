"""
Scenario 1+2 encoder variants for the nonlinear-task improvement attempt.

Adds explicit derived node values to FlowSenseEncoder that the base encoder
(run_problem3_classification_repro.py) discards:
  - accel: 2nd difference of Global_active_power (captures the curvature
    signal the nonlinear task's label condition (a) depends on)
  - veloc: 1st difference of Global_active_power
  - ratio_dev: per-timestep L1 deviation of sub-metering proportions from
    the running window's own mean proportions (captures signal (b))

Four variants (ablation): neither / accel+veloc only / ratio_dev only / both.
Each variant is its own encoder class; nothing in models/flowsense_field.py
or the RL control-task code is touched -- these classes only change the
classification/forecasting repro scripts, so Scenario 6 (regression check)
is answered by inspection: no shared control-task path is modified.

Does not modify or overwrite run_problem3_classification_repro.py.
"""
import numpy as np
import torch
import torch.nn as nn

from phase2_experiments.run_problem3_classification_repro import (
    GRID_T, CELL_VOL, NODE_POS_4, FEATURE_COLS, splits, loader, eval_binary, count_params,
)
from models.flowsense_field import rbf_interpolate, triple_integral_objective

SEED = 42


def _derived_channels(x, use_accel, use_ratio):
    """x: [B, T, F] raw feature window. Returns extra per-timestep channels."""
    gap = x[..., 0]  # Global_active_power
    extra = []
    if use_accel:
        veloc = torch.zeros_like(gap)
        veloc[:, 1:] = gap[:, 1:] - gap[:, :-1]
        accel = torch.zeros_like(gap)
        accel[:, 1:] = veloc[:, 1:] - veloc[:, :-1]
        extra += [veloc, accel]
    if use_ratio:
        sm = x[..., 4:7]  # Sub_metering_1/2/3
        ssum = sm.sum(-1, keepdim=True) + 1e-8
        props = sm / ssum
        running_mean = torch.cumsum(props, dim=1) / torch.arange(
            1, props.shape[1] + 1, device=props.device, dtype=props.dtype
        ).view(1, -1, 1)
        ratio_dev = (props - running_mean).abs().sum(-1)
        extra.append(ratio_dev)
    return extra


class FlowSenseEncoderV2(nn.Module):
    """Same mechanism as the base FlowSenseEncoder, plus optional accel/ratio_dev node channels."""
    def __init__(self, n_other_features, use_accel=False, use_ratio=False, hidden=64):
        super().__init__()
        self.use_accel = use_accel
        self.use_ratio = use_ratio
        n_extra_nodes = (2 if use_accel else 0) + (1 if use_ratio else 0)
        self.n_nodes = 4 + n_extra_nodes
        # extend NODE_POS_4 with duplicate "virtual" node positions for extra channels
        # (co-located with the aggregate/residual node -- same physical interpretation:
        # a whole-home derived signal, not tied to one specific room)
        extra_pos = NODE_POS_4[-1:].repeat(n_extra_nodes, 1) if n_extra_nodes > 0 else None
        self.register_buffer(
            "node_pos",
            torch.cat([NODE_POS_4, extra_pos], dim=0) if extra_pos is not None else NODE_POS_4,
        )
        self.u_target = nn.Parameter(torch.zeros(GRID_T.shape[0]))
        self.weight = nn.Parameter(torch.ones(GRID_T.shape[0]))
        self.gru = nn.GRU(1 + n_other_features, hidden, num_layers=2, batch_first=True)

    def forward(self, x):
        base_nodes = [
            x[..., 4], x[..., 5], x[..., 6],
            x[..., 0] - (x[..., 4] + x[..., 5] + x[..., 6]),
        ]
        extra_nodes = _derived_channels(x, self.use_accel, self.use_ratio)
        node_vals = torch.stack(base_nodes + extra_nodes, dim=-1)
        u = rbf_interpolate(node_vals, self.node_pos, GRID_T, sigma=1.5)
        J = triple_integral_objective(u, self.u_target.expand_as(u),
                                       torch.abs(self.weight).expand_as(u), CELL_VOL)
        other_feats = torch.cat([x[..., 1:4], x[..., 7:]], dim=-1)
        seq = torch.cat([J.unsqueeze(-1), other_feats], dim=-1)
        out, _ = self.gru(seq)
        return out[:, -1, :]


class FlowSenseClassifierV2(nn.Module):
    def __init__(self, use_accel=False, use_ratio=False):
        super().__init__()
        self.enc = FlowSenseEncoderV2(n_other_features=6, use_accel=use_accel, use_ratio=use_ratio)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)


def train_and_eval_variant(use_accel, use_ratio, epochs=15, lr=1e-3):
    torch.manual_seed(SEED)
    model = FlowSenseClassifierV2(use_accel=use_accel, use_ratio=use_ratio)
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
