"""
8 additional recent deep-learning baselines for Table III, run on the IDENTICAL
protocol as run_problem3_classification_repro.py (same parquet, same FEATURE_COLS,
same WINDOW=12, same time-based 70/15/15 split, same label rule, same
train_torch_model/eval_binary harness). Appends results into
phase3_results/problem3_classification_repro.json without disturbing existing keys.

Architectures (adapted to binary classification; Informer/Autoformer/PatchTST are
disclosed simplified, faithful-spirit adaptations of their published forecasting
architectures, not literal reproductions of the original repos):
  - TCN            Bai, Kolter & Koltun, arXiv:1803.01271, 2018
  - Transformer    Vaswani et al., NeurIPS 2017, arXiv:1706.03762
  - BiLSTM         Graves & Schmidhuber, IJCNN 2005
  - CNN-LSTM       standard hybrid, generic citation (no single paper claimed)
  - Informer       Zhou et al., AAAI 2021, arXiv:2012.07436 (simplified: single
                    ProbSparse-style sampled attention block, not full encoder-decoder)
  - Autoformer     Wu et al., NeurIPS 2021, arXiv:2106.13008 (simplified: moving-average
                    trend/seasonal decomposition + single auto-correlation block)
  - DLinear        Zeng et al., AAAI 2023, arXiv:2205.13504 (literal: trend+seasonal
                    decomposition, two linear heads)
  - PatchTST       Nie et al., ICLR 2023, arXiv:2211.14730 (simplified: patch
                    tokenization + single transformer encoder layer, channel-independent)
"""
import json
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from phase2_experiments.run_problem3_classification_repro import (
    splits, FEATURE_COLS, WINDOW, train_torch_model, count_params,
)

N_FEAT = len(FEATURE_COLS)
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


class TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k=3, dilation=1):
        super().__init__()
        pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, padding=pad, dilation=dilation)
        self.relu = nn.ReLU()
        self.pad = pad

    def forward(self, x):  # x: (B, C, T)
        out = self.conv(x)
        if self.pad > 0:
            out = out[:, :, :-self.pad]
        return self.relu(out)


class TCNClassifier(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.b1 = TCNBlock(n_features, hidden, k=3, dilation=1)
        self.b2 = TCNBlock(hidden, hidden, k=3, dilation=2)
        self.b3 = TCNBlock(hidden, hidden, k=3, dilation=4)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):  # x: (B, T, F)
        h = x.transpose(1, 2)
        h = self.b1(h); h = self.b2(h); h = self.b3(h)
        return self.head(h[:, :, -1]).squeeze(-1)


class TransformerClassifier(nn.Module):
    def __init__(self, n_features, d_model=64, nhead=4, nlayers=2):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, WINDOW, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128,
                                            batch_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(layer, nlayers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.proj(x) + self.pos
        h = self.encoder(h)
        return self.head(h[:, -1, :]).squeeze(-1)


class BiLSTMClassifier(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class CNNLSTMClassifier(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.conv = nn.Conv1d(n_features, hidden, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(out[:, -1, :]).squeeze(-1)


class InformerLiteClassifier(nn.Module):
    """Simplified single-block ProbSparse-style attention classifier."""
    def __init__(self, n_features, d_model=64, nhead=4, sample_k=6):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.sample_k = sample_k
        self.norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, d_model))
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.proj(x)
        k = min(self.sample_k, h.shape[1])
        idx = torch.linspace(0, h.shape[1] - 1, k).long()
        kv = h[:, idx, :]
        attn_out, _ = self.attn(h, kv, kv)
        h = self.norm(h + attn_out)
        h = self.norm(h + self.ff(h))
        return self.head(h[:, -1, :]).squeeze(-1)


class AutoformerLiteClassifier(nn.Module):
    """Moving-average trend/seasonal decomposition + single auto-correlation-like block."""
    def __init__(self, n_features, d_model=64, kernel=5):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.avg = nn.AvgPool1d(kernel, stride=1, padding=kernel // 2, count_include_pad=False)
        self.corr_proj_q = nn.Linear(d_model, d_model)
        self.corr_proj_k = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.proj(x)  # (B,T,D)
        trend = self.avg(h.transpose(1, 2)).transpose(1, 2)[:, :h.shape[1], :]
        seasonal = h - trend
        q = self.corr_proj_q(seasonal)
        k = self.corr_proj_k(seasonal)
        # auto-correlation approximated via FFT-based circular correlation
        q_f = torch.fft.rfft(q, dim=1)
        k_f = torch.fft.rfft(k, dim=1)
        corr = torch.fft.irfft(q_f * torch.conj(k_f), n=q.shape[1], dim=1)
        agg = self.norm(seasonal + corr) + trend
        return self.head(agg[:, -1, :]).squeeze(-1)


class DLinearClassifier(nn.Module):
    def __init__(self, n_features, kernel=5):
        super().__init__()
        self.avg = nn.AvgPool1d(kernel, stride=1, padding=kernel // 2, count_include_pad=False)
        self.lin_trend = nn.Linear(WINDOW * n_features, 32)
        self.lin_season = nn.Linear(WINDOW * n_features, 32)
        self.head = nn.Linear(64, 1)

    def forward(self, x):  # (B,T,F)
        trend = self.avg(x.transpose(1, 2)).transpose(1, 2)[:, :x.shape[1], :]
        seasonal = x - trend
        t = self.lin_trend(trend.reshape(trend.shape[0], -1))
        s = self.lin_season(seasonal.reshape(seasonal.shape[0], -1))
        return self.head(torch.cat([t, s], dim=-1)).squeeze(-1)


class PatchTSTLiteClassifier(nn.Module):
    """Channel-independent patch tokenization + single transformer encoder layer."""
    def __init__(self, n_features, patch_len=4, d_model=32, nhead=2):
        super().__init__()
        self.patch_len = patch_len
        n_patches = WINDOW // patch_len
        self.n_patches = n_patches
        self.proj = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=64,
                                            batch_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=64, batch_first=True)
        self.head = nn.Linear(d_model * n_features, 1)
        self.n_features = n_features

    def forward(self, x):  # (B,T,F)
        B, T, F = x.shape
        usable = self.n_patches * self.patch_len
        xp = x[:, :usable, :].reshape(B, self.n_patches, self.patch_len, F)
        xp = xp.permute(0, 3, 1, 2).reshape(B * F, self.n_patches, self.patch_len)
        h = self.proj(xp) + self.pos
        h = self.encoder(h)
        pooled = h.mean(dim=1)  # (B*F, d_model)
        pooled = pooled.reshape(B, F * pooled.shape[-1])
        return self.head(pooled).squeeze(-1)


MODELS = {
    "tcn": lambda: TCNClassifier(N_FEAT),
    "transformer": lambda: TransformerClassifier(N_FEAT),
    "bilstm": lambda: BiLSTMClassifier(N_FEAT),
    "cnn_lstm": lambda: CNNLSTMClassifier(N_FEAT),
    "informer_lite": lambda: InformerLiteClassifier(N_FEAT),
    "autoformer_lite": lambda: AutoformerLiteClassifier(N_FEAT),
    "dlinear": lambda: DLinearClassifier(N_FEAT),
    "patchtst_lite": lambda: PatchTSTLiteClassifier(N_FEAT),
}


def main():
    with open("phase3_results/problem3_classification_repro.json") as f:
        results = json.load(f)

    for name, ctor in MODELS.items():
        print(f"Training {name} ...")
        torch.manual_seed(SEED)
        model = ctor()
        res = train_torch_model(model, epochs=15, lr=1e-3)
        results[name] = res
        print(name, {k: v for k, v in res.items() if k != "confusion_matrix"})

    with open("phase3_results/problem3_classification_repro.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved.")


if __name__ == "__main__":
    main()
