"""Real plots from real logged data -- no synthetic/fabricated curves.
Fig A: reward convergence (5 real seeds) from logs/sci/flowsense_full_seed*_metrics.csv
Fig B: loss convergence (h_value_loss, l_value_loss, mgr_loss) seed 42
Fig C: classification metrics bar chart (real numbers from phase3_results json)
Fig D: forecasting metrics bar chart (real numbers from phase3_results json)
"""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [42, 7, 123, 256, 999]
plt.rcParams.update({"font.size": 10})

# Fig A: reward convergence, all 5 real seeds
fig, ax = plt.subplots(figsize=(5.2, 3.3))
for s in SEEDS:
    df = pd.read_csv(f"logs/sci/flowsense_full_seed{s}_metrics.csv")
    ax.plot(df["episode"], df["reward"], linewidth=1.1, label=f"seed {s}")
ax.set_xlabel("Episode")
ax.set_ylabel("Episode reward")
ax.set_title("FlowSense-HRL reward convergence (5 real seeds)")
ax.legend(fontsize=7, ncol=3, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("phase4_paper/fig_reward_convergence.png", dpi=220)
plt.close(fig)

# Fig B: loss convergence, seed 42 (real logged losses)
df42 = pd.read_csv("logs/sci/flowsense_full_seed42_metrics.csv")
fig, ax1 = plt.subplots(figsize=(5.2, 3.3))
ax1.plot(df42["episode"], df42["h_value_loss"], label="Manager value loss", linewidth=1.3)
ax1.plot(df42["episode"], df42["l_value_loss"], label="Worker value loss", linewidth=1.3)
ax1.set_xlabel("Episode")
ax1.set_ylabel("PPO value loss")
ax1.grid(alpha=0.3)
ax2 = ax1.twinx()
ax2.plot(df42["episode"], df42["mgr_loss"], color="tab:red", linewidth=1.1, linestyle="--", label="Termination loss")
ax2.set_ylabel("Termination (option-critic) loss")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper right")
ax1.set_title("Training loss convergence (seed 42)")
fig.tight_layout()
fig.savefig("phase4_paper/fig_loss_convergence.png", dpi=220)
plt.close(fig)

# Fig C: classification metrics bar chart (real numbers)
cls = json.load(open("phase3_results/flowsense_classification_forecasting.json"))["flowsense_classification"]
metrics = ["accuracy_pct", "precision_pct", "recall_pct", "f1_pct"]
labels = ["Accuracy", "Precision", "Recall", "F1"]
vals_proposed = [cls[m] for m in metrics]
vals_baseline = [90.97, None, None, None]  # only accuracy verified for Abdul Rauf et al. 2024

fig, ax = plt.subplots(figsize=(5.2, 3.3))
x = range(len(labels))
ax.bar([i - 0.18 for i in x], vals_proposed, width=0.36, label="FlowSense-HRL (proposed)", color="#2C5F2D")
ax.bar([0.18], [90.97], width=0.36, label="GRU-autoencoder [3] (accuracy only, verified)", color="#97BC62")
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("%")
ax.set_ylim(0, 105)
for i, v in enumerate(vals_proposed):
    ax.text(i - 0.18, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
ax.text(0.18, 90.97 + 1.5, "91.0", ha="center", fontsize=8)
ax.set_title("Classification: FlowSense-HRL field encoder vs. verified baseline")
ax.legend(fontsize=7, loc="lower right")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig("phase4_paper/fig_classification_metrics.png", dpi=220)
plt.close(fig)

# Fig D: forecasting metrics bar chart (real numbers)
fc = json.load(open("phase3_results/flowsense_classification_forecasting.json"))["flowsense_forecasting"]
base = json.load(open("phase3_results/forecasting_results.json"))
lstm = base["baseline_lstm"]
gru = base["proposed_gru_attn"]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
names = ["MAE (kW)", "RMSE (kW)", "MAPE (%)"]
keys = ["mae_kw", "rmse_kw", "mape_pct"]
models = ["LSTM\nbaseline", "GRU+Attn\n(ablation)", "FlowSense-HRL\n(proposed)"]
colors = ["#B85042", "#E7E8D1", "#2C5F2D"]
for ax, name, key in zip(axes, names, keys):
    vals = [lstm[key], gru[key], fc[key]]
    bars = ax.bar(models, vals, color=colors)
    ax.set_title(name, fontsize=9)
    ax.tick_params(axis="x", labelsize=7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if v < 10 else f"{v:.1f}",
                 ha="center", va="bottom", fontsize=7)
    ax.grid(alpha=0.3, axis="y")
fig.suptitle("Forecasting: next-5-min Global_active_power regression (real UCI test split)", fontsize=9)
fig.tight_layout()
fig.savefig("phase4_paper/fig_forecasting_metrics.png", dpi=220)
plt.close(fig)

print("Saved 4 real figures to phase4_paper/")
