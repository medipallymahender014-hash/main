import json
import uuid

NB_PATH = r"C:\Users\kalya\PD\STAGE_Net_Colab\STAGE_Net_Full_Colab.ipynb"


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)
cells = nb["cells"]

# ============================================================================
cells.append(md("## 5. Figures 3-5: Confusion Matrix, Metrics Bar, Training-Loss Curves (real, this run)"))
cells.append(code('''# Fig. 3 -- Confusion matrix (proposed model, real test-set predictions)
cm = proposed_metrics["confusion_matrix"]
fig, ax = plt.subplots(figsize=(4, 4))
mat = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
im = ax.imshow(mat, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=14)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred: Efficient", "Pred: Inefficient"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["True: Efficient", "True: Inefficient"])
ax.set_title("Fig. 3 -- Confusion Matrix (this run)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results", "fig3_confusion_matrix.png"), dpi=150)
plt.show()
print(f"TP={cm[\'TP\']} TN={cm[\'TN\']} FP={cm[\'FP\']} FN={cm[\'FN\']} | "
      f"acc={proposed_metrics[\'accuracy\']*100:.2f}% prec={proposed_metrics[\'precision\']*100:.2f}% "
      f"rec={proposed_metrics[\'recall\']*100:.2f}% f1={proposed_metrics[\'f1_score\']*100:.2f}% "
      f"AUC={proposed_metrics[\'auc\']:.4f} MCC={proposed_metrics[\'mcc\']:.4f}")'''))
cells.append(code('''# Fig. 4 -- Classification performance metrics bar chart (proposed model, real numbers)
metric_names = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "Balanced Acc"]
metric_vals = [proposed_metrics["accuracy"]*100, proposed_metrics["precision"]*100,
               proposed_metrics["recall"]*100, proposed_metrics["f1_score"]*100,
               proposed_metrics["specificity"]*100, proposed_metrics["balanced_accuracy"]*100]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(metric_names, metric_vals, color="#2f7d4f")
ax.set_ylabel("%"); ax.set_ylim(0, 105)
ax.set_title("Fig. 4 -- Classification Performance Metrics, Proposed Model (this run)")
for b, v in zip(bars, metric_vals):
    ax.text(b.get_x() + b.get_width()/2, v + 1, f"{v:.2f}", ha="center", fontsize=9)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results", "fig4_metrics_bar.png"), dpi=150)
plt.show()'''))
cells.append(code('''# Fig. 5 -- Training-loss convergence, all 3 trainable methods (real, logged this run)
# (context-only MLP and context+GRU don\'t log per-epoch loss in train_eval() above;
#  rerun a short logged pass for plotting purposes only -- same real training, just
#  also recording the loss curve this time)
def train_log_loss(m, Xc_tr, y_tr, epochs):
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); loss_fn = nn.CrossEntropyLoss()
    n = len(y_tr); hist = []
    for ep in range(epochs):
        m.train(); idx = torch.randperm(n, device=DEVICE); tot = 0.0
        for i in range(0, n, 256):
            b = idx[i:i + 256]; opt.zero_grad()
            loss = loss_fn(m(Xc_tr[b]), y_tr[b]); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        hist.append(tot / n)
    return hist

mlp_loss_hist = train_log_loss(ContextMLP().to(DEVICE), Xc_tr, y_tr, epochs=13)
gru_loss_hist = train_log_loss(ContextGRU().to(DEVICE), Xc_tr, y_tr, epochs=13)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, len(mlp_loss_hist)+1), mlp_loss_hist, label="Context-Only MLP", marker="o", ms=3)
ax.plot(range(1, len(gru_loss_hist)+1), gru_loss_hist, label="Context+GRU (ablation)", marker="s", ms=3)
ax.plot(range(1, len(train_loss_history)+1), train_loss_history, label="Proposed (Gated CGRU+GAT)", marker="^", ms=3)
ax.set_xlabel("Epoch"); ax.set_ylabel("Training Loss")
ax.set_title("Fig. 5 -- Training-Loss Convergence, Trainable Methods (this run)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results", "fig5_training_loss.png"), dpi=150)
plt.show()'''))

# ============================================================================
cells.append(md("## 6. Table III (Classification Rows) -- Real Parameter Counts + CPU Latency"))
cells.append(code('''def measure_latency_ms(fn, n_reps=200, n_warmup=20, n_trials=5):
    for _ in range(n_warmup):
        fn()
    trial_ms = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        for _ in range(n_reps):
            fn()
        t1 = time.perf_counter()
        trial_ms.append((t1 - t0) / n_reps * 1000.0)
    return float(np.median(trial_ms))

_x_one, _n_one = Xc_te[:1].to("cpu"), Xn_te[:1].to("cpu")
model_cpu = UCIClassifier().to("cpu"); model_cpu.load_state_dict(model.state_dict()); model_cpu.eval()
m2_cpu = ContextMLP().to("cpu"); m2_cpu.load_state_dict(m2.state_dict()); m2_cpu.eval()
m3_cpu = ContextGRU().to("cpu"); m3_cpu.load_state_dict(m3.state_dict()); m3_cpu.eval()

with torch.no_grad():
    lat_proposed = measure_latency_ms(lambda: model_cpu(_x_one, _n_one))
    lat_mlp      = measure_latency_ms(lambda: m2_cpu(_x_one))
    lat_gru      = measure_latency_ms(lambda: m3_cpu(_x_one))

print("Table III (classification rows, this run):")
print(f"  {\'Component\':38s} {\'Parameters\':>12s}  {\'Latency\':>10s}")
print(f"  {\'Context-Only MLP\':38s} {mlp_metrics[\'n_model_parameters\']:>12,}  {lat_mlp:>9.2f} ms")
print(f"  {\'Context-GRU (no graph, ablation)\':38s} {gru_metrics[\'n_model_parameters\']:>12,}  {lat_gru:>9.2f} ms")
print(f"  {\'Gated Context-GRU + GAT (proposed)\':38s} {n_params_proposed:>12,}  {lat_proposed:>9.2f} ms")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 2b written. Total cells:", len(cells))
