"""
Scenarios 1+2: 2x2 ablation of FlowSenseEncoderV2's extra node channels
(accel/veloc vs ratio_dev) on the nonlinear-task label from
run_problem3b_nonlinear_task.py. Real training runs, 4 variants:
  neither (= base FlowSenseEncoder, reconfirms problem3b's original number)
  accel_only
  ratio_only
  both
No other baseline models are touched. Does not overwrite problem3b_nonlinear_task.json.
"""
import json
import sys
import numpy as np
import torch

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

class_dist = {name: {"n": int(len(y)), "pos": int(y.sum()), "neg": int(len(y) - y.sum()),
                      "pos_frac": float(y.mean())}
              for name, (X, y) in splits_new.items()}
print("class distribution (nonlinear label, reconfirmed):", json.dumps(class_dist))

import phase2_experiments.run_problem3_classification_repro as base
base.splits = splits_new

import phase2_experiments.run_problem3_classification_repro_v2 as v2
v2.splits = splits_new  # redirect this module's imported `splits` reference too

results = {"class_distribution": class_dist, "label_rule": "identical to problem3b_nonlinear_task.json"}

variants = {
    "neither": dict(use_accel=False, use_ratio=False),
    "accel_only": dict(use_accel=True, use_ratio=False),
    "ratio_only": dict(use_accel=False, use_ratio=True),
    "both": dict(use_accel=True, use_ratio=True),
}

for name, kwargs in variants.items():
    print(f"Training variant '{name}'...")
    res = v2.train_and_eval_variant(**kwargs)
    results[name] = res
    print(name, {k: v for k, v in res.items() if k != "confusion_matrix"})

with open("phase3_results/problem3b_scenario12_ablation.json", "w") as f:
    json.dump(results, f, indent=2)
print("saved phase3_results/problem3b_scenario12_ablation.json")

print("\nFINAL RANKING (scenario 1+2 ablation, by ROC-AUC):")
ranking = sorted(((k, v["roc_auc"]) for k, v in results.items() if isinstance(v, dict) and "roc_auc" in v),
                  key=lambda kv: -kv[1])
for i, (name, auc) in enumerate(ranking, 1):
    print(f"{i}. {name}: {auc:.4f}")
print("\nReference target to beat (PatchTST-lite from problem3b_nonlinear_task.json): 0.7716 ROC-AUC")
