"""
Task-complexity sensitivity analysis (real experiment, not synthetic data):
tests the hypothesis that the ORIGINAL classification task (per-day 40th-
percentile threshold on raw Global_active_power) is largely linear/axis-
aligned-splittable -- motivated by DLinear exactly tying FlowSense-HRL's
accuracy and Random Forest/XGBoost winning outright on that task.

New, harder label (decided once, before any run, not tuned for a preferred
outcome): for each 12-step window, let g be the window's Global_active_power
series. Define:
  accel      = second difference of a 3-point moving average of g
               (approximates d^2(power)/dt^2 over the window)
  accel_pctl = accel's value at the LAST timestep, ranked against the
               distribution of that quantity over the SAME CALENDAR DAY
  ratio_dev  = L1 deviation of (Sub_metering_1, Sub_metering_2, Sub_metering_3)
               at the last timestep, normalized to proportions of their sum,
               from that day's own mean proportions
Label = 1 iff BOTH:
  (a) accel_pctl > 60th percentile of the day's own accel distribution
  (b) ratio_dev  > 60th percentile of the day's own ratio_dev distribution
This is an AND of two independently-thresholded nonlinear (curvature,
proportion-deviation) signals -- not recoverable by a single raw-feature
axis-aligned split or a linear combination of raw features, unlike the
original label.

Reuses the exact same parquet, FEATURE_COLS, WINDOW, split protocol as
run_problem3_classification_repro.py and run_problem3_dl_baselines_extra.py.
Every model class is imported, not reimplemented. Run once; no label-design
iteration.
"""
import json
import sys
import numpy as np
import pandas as pd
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

df = pd.read_parquet("data/phase2_hybrid/online_processed/uci_ihepc_5min.parquet")
day = df.index.date  # DatetimeIndex -> calendar day, matching data/download_uci.py's own grouping
df = df.reset_index(drop=True)

# ---------------- build the new nonlinear label (once, on the full df) ----------------
gap = df["Global_active_power"].values.astype(np.float64)
sm1 = df["Sub_metering_1"].values.astype(np.float64)
sm2 = df["Sub_metering_2"].values.astype(np.float64)
sm3 = df["Sub_metering_3"].values.astype(np.float64)

ma3 = pd.Series(gap).rolling(3, min_periods=1).mean().values
accel = np.diff(ma3, n=2, prepend=[ma3[0], ma3[0]])  # second difference, same length

ssum = sm1 + sm2 + sm3 + 1e-8
p1, p2, p3 = sm1 / ssum, sm2 / ssum, sm3 / ssum

day_df = pd.DataFrame({"day": day, "accel": accel, "p1": p1, "p2": p2, "p3": p3})
day_mean = day_df.groupby("day")[["p1", "p2", "p3"]].transform("mean")
ratio_dev = (day_df[["p1", "p2", "p3"]] - day_mean).abs().sum(axis=1).values

accel_pctl = day_df.groupby("day")["accel"].rank(pct=True).values
ratio_pctl = pd.Series(ratio_dev).groupby(day_df["day"]).rank(pct=True).values

new_label = ((accel_pctl > 0.60) & (ratio_pctl > 0.60)).astype(np.float32)
df["label_nonlinear"] = new_label

print(f"new label positive rate: {new_label.mean()*100:.2f}%  (n={len(new_label)})")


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

class_dist = {name: {"n": int(len(y)), "pos": int(y.sum()), "neg": int(len(y) - y.sum()),
                      "pos_frac": float(y.mean())}
              for name, (X, y) in splits_new.items()}
print("class distribution (new nonlinear label):", json.dumps(class_dist, indent=2))

# ---------------- monkey-patch the shared harness's `splits` global, then import models ----------------
import phase2_experiments.run_problem3_classification_repro as base
base.splits = splits_new  # redirect loader()/train_torch_model()/run_tree_model() to the new label

from phase2_experiments.run_problem3_classification_repro import (
    FlowSenseClassifier, LSTMClassifier, GRUClassifier, GRUAttnClassifier,
    train_torch_model, run_tree_model, count_params,
)

import phase2_experiments.run_problem3_dl_baselines_extra as extra
extra.splits = splits_new  # same redirect for the 8-baseline module (it imports `splits` by reference
                            # at import time, so also patch train_torch_model's closure via base module,
                            # which `extra` reuses directly)

results = {
    "task_definition": __doc__,
    "class_distribution": class_dist,
}

MODEL_CTORS = {
    "flowsense_hrl": lambda: FlowSenseClassifier(),
    "lstm": lambda: LSTMClassifier(len(FEATURE_COLS)),
    "gru_plain": lambda: GRUClassifier(len(FEATURE_COLS)),
    "gru_attention": lambda: GRUAttnClassifier(len(FEATURE_COLS)),
    "tcn": lambda: extra.TCNClassifier(len(FEATURE_COLS)),
    "transformer": lambda: extra.TransformerClassifier(len(FEATURE_COLS)),
    "bilstm": lambda: extra.BiLSTMClassifier(len(FEATURE_COLS)),
    "cnn_lstm": lambda: extra.CNNLSTMClassifier(len(FEATURE_COLS)),
    "informer_lite": lambda: extra.InformerLiteClassifier(len(FEATURE_COLS)),
    "autoformer_lite": lambda: extra.AutoformerLiteClassifier(len(FEATURE_COLS)),
    "dlinear": lambda: extra.DLinearClassifier(len(FEATURE_COLS)),
    "patchtst_lite": lambda: extra.PatchTSTLiteClassifier(len(FEATURE_COLS)),
}

for name, ctor in MODEL_CTORS.items():
    print(f"Training {name} on nonlinear task...")
    torch.manual_seed(SEED)
    model = ctor()
    res = base.train_torch_model(model, epochs=15, lr=1e-3)
    results[name] = res
    print(name, {k: v for k, v in res.items() if k != "confusion_matrix"})

print("Random Forest on nonlinear task...")
results["random_forest"] = base.run_tree_model("random_forest")
print("XGBoost on nonlinear task...")
results["xgboost"] = base.run_tree_model("xgboost")

with open("phase3_results/problem3b_nonlinear_task.json", "w") as f:
    json.dump(results, f, indent=2)
print("saved phase3_results/problem3b_nonlinear_task.json")

ranking = sorted(((k, v["accuracy_pct"]) for k, v in results.items() if isinstance(v, dict) and "accuracy_pct" in v),
                  key=lambda kv: -kv[1])
print("\nFINAL RANKING (nonlinear task, by accuracy):")
for i, (name, acc) in enumerate(ranking, 1):
    print(f"{i}. {name}: {acc:.2f}%")
