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
cells.append(md("""## 2. Real Dataset + Table I (UCI Sub-Metering -> Graph Node Mapping)

`IHEPC_CHANNEL_MAP` below is the real mapping from `data/preprocessor.py`: the
UCI dataset's 3 official sub-metering channels map onto 7 of 16 appliance-node
slots; the remaining 9 slots are a scaled `Global_active_power` proxy (already
baked into the cached `node_features` array by the real preprocessing pipeline
that produced this `.npz` file)."""))
cells.append(code('''IHEPC_CHANNEL_MAP = {
    "Sub_metering_1": [2, 3, 5],   # kitchen circuit -> washing machine, dishwasher, dryer
    "Sub_metering_2": [7, 8],      # laundry circuit -> microwave, oven
    "Sub_metering_3": [0, 4],      # water-heater/HVAC circuit -> HVAC, water heater
}
REAL_NODE_IDS = sorted({i for ids in IHEPC_CHANNEL_MAP.values() for i in ids})

d = np.load(DATA_NPZ)
contexts, node_features, labels = d["contexts"], d["node_features"], d["labels"]
T = len(labels)
print(f"Loaded real processed UCI data: T={T} samples, context_dim={contexts.shape[1]}, "
      f"node_features shape={node_features.shape[1:]}, label balance={np.bincount(labels)}")
assert T == 25907, f"Expected 25,907 samples (matches paper); got {T}"

print("\\nTable I -- UCI sub-metering -> graph load-group node mapping:")
for channel, node_ids in IHEPC_CHANNEL_MAP.items():
    print(f"  {channel:16s} -> nodes {node_ids}")
print(f"\\n{len(REAL_NODE_IDS)} real UCI-backed load-group nodes: {REAL_NODE_IDS} "
      f"(remaining {16 - len(REAL_NODE_IDS)} of 16 slots are a scaled Global_active_power proxy).")'''))

# ============================================================================
cells.append(md("""## 3. Path A -- Real Classification Modules (verbatim from `models/contextual_input.py`
and `models/graph_attention.py`)"""))
cells.append(code('''class ContextualInputModule(nn.Module):
    """Contextual Input Module -- GRU-based temporal encoder.
    Input:  (B, T, F) with T=history_window, F=context_dim
    Output: (B, output_dim) contextual embedding"""
    def __init__(self, input_dim: int = 11, hidden_dim: int = 128, output_dim: int = 128,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm     = nn.LayerNorm(input_dim)
        self.proj     = nn.Linear(input_dim, 64)
        self.gru      = nn.GRU(64, hidden_dim, num_layers=n_layers,
                               batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.out_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = F.elu(self.proj(x))
        _, h = self.gru(x)
        h_last = self.dropout(h[-1])
        return self.out_proj(h_last)'''))
cells.append(code('''# Graph Intelligence Layer -- pure-PyTorch GAT (verbatim fallback path from
# models/graph_attention.py; used automatically since torch_geometric is not
# installed in this self-contained notebook by design).
class _PureGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads, concat, dropout):
        super().__init__()
        self.heads, self.concat, self.out_dim = heads, concat, out_dim
        self.W = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.a = nn.Parameter(torch.zeros(1, heads, 2 * out_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(self, x, edge_index):
        N = x.size(0)
        Wh = self.W(x).view(N, self.heads, self.out_dim)
        src, dst = edge_index[0], edge_index[1]
        Wh_src, Wh_dst = Wh[src], Wh[dst]
        e = (self.a * torch.cat([Wh_src, Wh_dst], dim=-1)).sum(-1)
        e = F.leaky_relu(e, 0.2)
        alpha = torch.zeros(N, N, self.heads, device=x.device)
        alpha[src, dst] = e
        alpha = F.softmax(alpha, dim=1)
        alpha = self.dropout(alpha)
        out = torch.einsum("ijh,jhd->ihd", alpha, Wh)
        if self.concat:
            return F.elu(out.reshape(N, self.heads * self.out_dim))
        return F.elu(out.mean(dim=1))


class _PureGATModule(nn.Module):
    def __init__(self, node_dim, hidden_dim, output_dim, heads, dropout):
        super().__init__()
        self.layer1 = _PureGATLayer(node_dim, hidden_dim, heads, concat=True, dropout=dropout)
        self.layer2 = _PureGATLayer(hidden_dim * heads, output_dim, heads, concat=False, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch=None):
        x = self.layer1(x, edge_index)
        x = self.drop(x)
        x = self.layer2(x, edge_index)
        if batch is None:
            return x.mean(dim=0, keepdim=True)
        B = int(batch.max().item()) + 1
        out = torch.zeros(B, x.size(-1), device=x.device)
        count = torch.zeros(B, 1, device=x.device)
        out.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
        count.scatter_add_(0, batch.unsqueeze(-1), torch.ones(len(x), 1, device=x.device))
        return out / count.clamp(min=1)


class GraphAttentionModule(nn.Module):
    """GAT module: node_dim -> hidden_dim (x heads concat) -> output_dim (mean-pool heads)."""
    def __init__(self, node_dim: int = 32, hidden_dim: int = 64, output_dim: int = 64,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.output_dim = output_dim
        self._gat = _PureGATModule(node_dim, hidden_dim, output_dim, heads, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        return self._gat(x, edge_index, batch)'''))

# ============================================================================
cells.append(md("""## 4. Path A -- Train the Real Gated Classifier + 3 Baselines From Scratch

Verbatim training logic from `run_ieee_uci_eval.py` (proposed gated model) and
`run_ieee_uci_baselines.py` (rule-based, context-only MLP, context+GRU
ablation), reproducing Table V and the classification rows of Table III."""))
cells.append(code('''HISTORY = 60
X_ctx, X_node, y = [], [], []
for t in range(HISTORY, T):
    X_ctx.append(contexts[t - HISTORY:t])
    X_node.append(node_features[t, REAL_NODE_IDS])
    y.append(labels[t])
X_ctx = np.stack(X_ctx).astype(np.float32)
X_node = np.stack(X_node).astype(np.float32)
y = np.array(y, dtype=np.int64)
N = len(y)

n_train = int(N * 0.70); n_val = int(N * 0.15)
tr, va, te = slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, N)
print(f"Split: train={n_train}  val={n_val}  test={N - n_train - n_val}")

n_nodes = len(REAL_NODE_IDS)
src, dst = [], []
for i in range(n_nodes):
    for j in range(n_nodes):
        if i != j:
            src.append(i); dst.append(j)
edge_index = torch.tensor([src, dst], dtype=torch.long, device=DEVICE)

def to_t(a): return torch.tensor(a, device=DEVICE)
Xc_tr, Xn_tr, y_tr = to_t(X_ctx[tr]), to_t(X_node[tr]), to_t(y[tr])
Xc_va, Xn_va, y_va = to_t(X_ctx[va]), to_t(X_node[va]), to_t(y[va])
Xc_te, Xn_te, y_te = to_t(X_ctx[te]), to_t(X_node[te]), to_t(y[te])

def confusion_metrics(y_true, y_pred):
    TP = int(np.sum((y_pred == 1) & (y_true == 1))); TN = int(np.sum((y_pred == 0) & (y_true == 0)))
    FP = int(np.sum((y_pred == 1) & (y_true == 0))); FN = int(np.sum((y_pred == 0) & (y_true == 1)))
    acc = (TP + TN) / max(TP + TN + FP + FN, 1); prec = TP / max(TP + FP, 1); rec = TP / max(TP + FN, 1)
    spec = TN / max(TN + FP, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-8); bal = (rec + spec) / 2
    denom = np.sqrt(float(TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = ((TP * TN) - (FP * FN)) / denom if denom > 0 else 0.0
    return {"confusion_matrix": {"TP": TP, "TN": TN, "FP": FP, "FN": FN}, "accuracy": acc,
            "precision": prec, "recall": rec, "specificity": spec, "f1_score": f1,
            "balanced_accuracy": bal, "mcc": mcc}

def iterate_batches(Xc, Xn, yv, batch, shuffle=True):
    n = len(yv)
    idx = torch.randperm(n, device=DEVICE) if shuffle else torch.arange(n, device=DEVICE)
    for i in range(0, n, batch):
        b = idx[i:i + batch]
        yield Xc[b], Xn[b], yv[b]'''))
cells.append(code('''class UCIClassifier(nn.Module):
    """Real gated-residual fusion (verbatim from run_ieee_uci_eval.py): the graph
    branch is projected into the context embedding's space and mixed in through a
    learnable sigmoid gate initialized near zero."""
    def __init__(self):
        super().__init__()
        self.ctx_encoder = ContextualInputModule(input_dim=11, hidden_dim=128, output_dim=128)
        self.gat = GraphAttentionModule(node_dim=32, hidden_dim=64, output_dim=64, heads=4)
        self.graph_proj = nn.Linear(64, 128)
        self.gate = nn.Linear(128 + 64, 128)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        self.head = nn.Sequential(nn.Linear(128, 96), nn.ReLU(), nn.Dropout(0.2), nn.Linear(96, 2))

    def forward(self, ctx_seq, node_feats):
        ctx_emb = self.ctx_encoder(ctx_seq)
        B = node_feats.size(0)
        flat_nodes = node_feats.reshape(B * n_nodes, 32)
        batch_idx = torch.arange(B, device=node_feats.device).repeat_interleave(n_nodes)
        rep_edges = torch.cat([edge_index + b * n_nodes for b in range(B)], dim=1)
        graph_emb = self.gat(flat_nodes, rep_edges, batch=batch_idx)
        g = torch.sigmoid(self.gate(torch.cat([ctx_emb, graph_emb], dim=-1)))
        fused = ctx_emb + g * self.graph_proj(graph_emb)
        return self.head(fused)

model = UCIClassifier().to(DEVICE)
n_params_proposed = sum(p.numel() for p in model.parameters())
print(f"UCIClassifier (proposed, gated CGRU+GAT) parameters: {n_params_proposed:,}")

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
BATCH, EPOCHS, patience = 256, 60, 10
best_val_acc, best_state, bad_epochs = 0.0, None, 0
train_loss_history = []
for epoch in range(1, EPOCHS + 1):
    model.train(); tot_loss = 0.0
    for xc, xn, yb in iterate_batches(Xc_tr, Xn_tr, y_tr, BATCH, shuffle=True):
        opt.zero_grad(); logits = model(xc, xn); loss = loss_fn(logits, yb)
        loss.backward(); opt.step(); tot_loss += loss.item() * len(yb)
    tot_loss /= n_train; train_loss_history.append(tot_loss)
    model.eval()
    with torch.no_grad():
        val_logits = torch.cat([model(xc, xn) for xc, xn, _ in iterate_batches(Xc_va, Xn_va, y_va, BATCH, shuffle=False)])
        val_acc = (val_logits.argmax(-1) == y_va).float().mean().item()
    if epoch % 10 == 0 or epoch == 1:
        print(f"epoch {epoch:3d}  train_loss={tot_loss:.4f}  val_acc={val_acc:.4f}")
    if val_acc > best_val_acc:
        best_val_acc, best_state, bad_epochs = val_acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch}"); break

model.load_state_dict(best_state); model.eval()
with torch.no_grad():
    test_logits = torch.cat([model(xc, xn) for xc, xn, _ in iterate_batches(Xc_te, Xn_te, y_te, BATCH, shuffle=False)])
    test_pred = test_logits.argmax(-1).cpu().numpy()
    test_prob = torch.softmax(test_logits, dim=-1)[:, 1].cpu().numpy()
proposed_metrics = confusion_metrics(y[te], test_pred)
proposed_metrics["auc"] = float(roc_auc_score(y[te], test_prob))
proposed_metrics["n_model_parameters"] = n_params_proposed
proposed_metrics["train_loss_history"] = train_loss_history
print(json.dumps({k: v for k, v in proposed_metrics.items() if k != "train_loss_history"}, indent=2))'''))
cells.append(code('''# --- Real 3 baselines (verbatim logic from run_ieee_uci_baselines.py) ---
ctx_last = X_ctx[:, -1, :]
occ, price = ctx_last[:, 4], ctx_last[:, 5]
rule_pred = ((occ > 0.5) & (price > np.median(price))).astype(np.int64)
rule_metrics = confusion_metrics(y[te], rule_pred[te])
rule_metrics["auc"] = None
rule_metrics["n_model_parameters"] = 0

def train_eval(m, Xc_tr, y_tr, Xc_va, y_va, Xc_te, y_te, epochs=30, patience=5):
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); loss_fn = nn.CrossEntropyLoss()
    best_acc, best_state, bad, n = 0.0, None, 0, len(y_tr)
    for ep in range(1, epochs + 1):
        m.train(); idx = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 256):
            b = idx[i:i + 256]; opt.zero_grad()
            loss = loss_fn(m(Xc_tr[b]), y_tr[b]); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            val_acc = (m(Xc_va).argmax(-1) == y_va).float().mean().item()
        if val_acc > best_acc:
            best_acc, best_state, bad = val_acc, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        logits = m(Xc_te); pred = logits.argmax(-1).cpu().numpy()
        prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return pred, prob

class ContextMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(11, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))
    def forward(self, x): return self.net(x[:, -1, :])

class ContextGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = ContextualInputModule(input_dim=11, hidden_dim=128, output_dim=128)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))
    def forward(self, x): return self.head(self.enc(x))

m2 = ContextMLP().to(DEVICE)
pred2, prob2 = train_eval(m2, Xc_tr, y_tr, Xc_va, y_va, Xc_te, y_te)
mlp_metrics = confusion_metrics(y[te], pred2)
mlp_metrics["auc"] = float(roc_auc_score(y[te], prob2))
mlp_metrics["n_model_parameters"] = sum(p.numel() for p in m2.parameters())

m3 = ContextGRU().to(DEVICE)
pred3, prob3 = train_eval(m3, Xc_tr, y_tr, Xc_va, y_va, Xc_te, y_te)
gru_metrics = confusion_metrics(y[te], pred3)
gru_metrics["auc"] = float(roc_auc_score(y[te], prob3))
gru_metrics["n_model_parameters"] = sum(p.numel() for p in m3.parameters())

print("Table V (this run, freshly trained from scratch):")
for name, m in [("Rule-Based", rule_metrics), ("Context-Only MLP", mlp_metrics),
                ("Context+GRU (ablation)", gru_metrics), ("Proposed (Gated CGRU+GAT)", proposed_metrics)]:
    print(f"  {name:28s} acc={m[\'accuracy\']*100:.2f}%  f1={m[\'f1_score\']*100:.2f}%  mcc={m[\'mcc\']:.4f}  params={m[\'n_model_parameters\']:,}")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 2 written. Total cells:", len(cells))
