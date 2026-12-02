"""
GRU Autoencoder baseline (Abdul Rauf et al. 2024-style anomaly detection),
added as a Deep-Learning Related-Work Baseline Reproduction.

Reuses the exact same data/windowing/split as
run_problem3_classification_repro.py. Trains an encoder-GRU -> bottleneck ->
decoder-GRU reconstruction model ONLY on label=0 ("normal"/majority class)
training windows, matching the anomaly-detection framing where the
autoencoder learns normal behavior and flags high-reconstruction-error
windows as anomalies. This is a DIFFERENT task formulation (unsupervised
reconstruction-based anomaly detection) from the other models in Table III
(direct supervised binary classification) -- exactly like the existing
disclosure that Abdul Rauf et al.'s own 90.97% is "a different task
formulation," this is NOT a strictly fair same-objective comparison and
must not be presented as one.

Threshold selection: the reconstruction-error threshold that maximizes F1
is chosen on the VALIDATION split (not the test split), then applied fixed
to the test split -- standard anomaly-detection practice, avoids tuning on
the test set.
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

WINDOW = 12
FEATURE_COLS = ["Global_active_power", "Global_reactive_power", "Voltage",
                "Global_intensity", "Sub_metering_1", "Sub_metering_2",
                "Sub_metering_3", "sin_h", "cos_h", "price"]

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


class GRUAutoencoder(nn.Module):
    def __init__(self, n_features, hidden=64, bottleneck=16):
        super().__init__()
        self.encoder = nn.GRU(n_features, hidden, num_layers=2, batch_first=True)
        self.to_bottleneck = nn.Linear(hidden, bottleneck)
        self.from_bottleneck = nn.Linear(bottleneck, hidden)
        self.decoder = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.out_proj = nn.Linear(hidden, n_features)
        self.window = WINDOW

    def forward(self, x):
        _, h_n = self.encoder(x)
        h_last = h_n[-1]
        z = self.to_bottleneck(h_last)
        dec_in = self.from_bottleneck(z).unsqueeze(1).repeat(1, self.window, 1)
        dec_out, _ = self.decoder(dec_in)
        return self.out_proj(dec_out)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    # Train ONLY on label=0 ("normal") training windows.
    X_train_normal = X_train[y_train == 0]

    model = GRUAutoencoder(n_features=len(FEATURE_COLS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_normal), torch.tensor(X_train_normal)),
        batch_size=128, shuffle=True)

    EPOCHS = 15
    for ep in range(EPOCHS):
        model.train()
        ep_loss = 0.0
        for xb, _ in train_loader:
            opt.zero_grad()
            recon = model(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * xb.shape[0]
        print(f"epoch {ep}: train_recon_mse={ep_loss/len(X_train_normal):.6f}", flush=True)

    model.eval()

    def recon_error(X):
        with torch.no_grad():
            recon = model(torch.tensor(X))
            err = ((recon - torch.tensor(X)) ** 2).mean(dim=(1, 2)).numpy()
        return err

    err_val = recon_error(X_val)
    err_test = recon_error(X_test)

    # Pick threshold maximizing F1 on VALIDATION split only.
    thresholds = np.quantile(err_val, np.linspace(0.01, 0.99, 199))
    best_f1, best_thresh = -1.0, thresholds[0]
    for t in thresholds:
        pred_val = (err_val > t).astype(float)
        tp = ((pred_val == 1) & (y_val == 1)).sum()
        fp = ((pred_val == 1) & (y_val == 0)).sum()
        fn = ((pred_val == 0) & (y_val == 1)).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t

    pred_test = (err_test > best_thresh).astype(float)
    tp = int(((pred_test == 1) & (y_test == 1)).sum())
    tn = int(((pred_test == 0) & (y_test == 0)).sum())
    fp = int(((pred_test == 1) & (y_test == 0)).sum())
    fn = int(((pred_test == 0) & (y_test == 1)).sum())
    acc = (tp + tn) / len(y_test)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    try:
        roc_auc = float(roc_auc_score(y_test, err_test))
        pr_auc = float(average_precision_score(y_test, err_test))
    except ValueError:
        roc_auc = pr_auc = float("nan")

    result = {
        "model": "GRU Autoencoder (Abdul Rauf et al. 2024-style)",
        "task_formulation": "UNSUPERVISED reconstruction-based anomaly detection "
                             "(trained only on label=0 windows; flags high-"
                             "reconstruction-error windows as the minority class) "
                             "-- NOT the same task formulation as the other models in "
                             "this table, which are direct SUPERVISED binary "
                             "classifiers trained on both classes. Comparison is "
                             "contextual only, exactly as already disclosed for Abdul "
                             "Rauf et al.'s own externally-reported 90.97% figure.",
        "threshold_selection": "reconstruction-error threshold maximizing F1 on the "
                                "VALIDATION split only, then applied fixed to test",
        "threshold_value": float(best_thresh),
        "val_f1_at_threshold": float(best_f1),
        "params": int(count_params(model)),
        "accuracy_pct": acc * 100, "precision_pct": prec * 100,
        "recall_pct": rec * 100, "f1_pct": f1 * 100,
        "roc_auc": roc_auc, "pr_auc": pr_auc,
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
    }
    print(json.dumps(result, indent=2))

    out_path = "phase3_results/problem3_classification_repro.json"
    with open(out_path) as f:
        existing = json.load(f)
    existing["gru_autoencoder"] = result
    with open(out_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Added 'gru_autoencoder' key to {out_path}")


if __name__ == "__main__":
    main()
