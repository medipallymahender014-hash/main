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
cells.append(md("## 10. Real PPO Infrastructure (verbatim from `training/ppo_trainer.py`, "
                 "`training/train_baselines.py`)"))
cells.append(code('''from dataclasses import dataclass as _dc

@_dc
class Transition:
    context: np.ndarray; node_features: np.ndarray; edge_index: np.ndarray
    edge_attr: np.ndarray; n_edges: int; high_action: int; low_actions: np.ndarray
    high_log_prob: float; low_log_prob: float; high_value: float; low_value: float
    reward: float; done: bool

class RolloutBuffer:
    """Buffer for the hierarchical (Manager/Worker) STAGE-Net model."""
    def __init__(self, capacity=10000):
        self.capacity = capacity; self.buffer = []; self._ptr = 0

    def push(self, t):
        if len(self.buffer) < self.capacity: self.buffer.append(t)
        else: self.buffer[self._ptr % self.capacity] = t
        self._ptr += 1

    def __len__(self): return len(self.buffer)
    def clear(self): self.buffer.clear(); self._ptr = 0

    def to_tensors(self, device, gamma=0.95, gae_lambda=0.95):
        n = len(self.buffer)
        if n == 0: return None
        contexts = torch.FloatTensor(np.stack([t.context for t in self.buffer])).to(device)
        node_feats = torch.FloatTensor(np.stack([t.node_features for t in self.buffer])).to(device)
        high_actions = torch.LongTensor([t.high_action for t in self.buffer]).to(device)
        low_actions = torch.LongTensor(np.stack([t.low_actions for t in self.buffer])).to(device)
        h_log_probs = torch.FloatTensor([t.high_log_prob for t in self.buffer]).to(device)
        l_log_probs = torch.FloatTensor([t.low_log_prob for t in self.buffer]).to(device)
        h_values = torch.FloatTensor([t.high_value for t in self.buffer]).to(device)
        l_values = torch.FloatTensor([t.low_value for t in self.buffer]).to(device)
        rewards = torch.FloatTensor([t.reward for t in self.buffer]).to(device)
        dones = torch.FloatTensor([float(t.done) for t in self.buffer]).to(device)
        edge_index = torch.LongTensor(self.buffer[0].edge_index).to(device)
        edge_attr = torch.FloatTensor(self.buffer[0].edge_attr).to(device)
        n_edges = torch.LongTensor([self.buffer[0].n_edges]).to(device)
        h_adv = self._compute_gae(rewards, h_values, dones, gamma, gae_lambda)
        l_adv = self._compute_gae(rewards, l_values, dones, gamma, gae_lambda)
        return {"contexts": contexts, "node_features": node_feats, "edge_index": edge_index,
                "edge_attr": edge_attr, "n_edges": n_edges, "high_actions": high_actions,
                "low_actions": low_actions, "h_log_probs_old": h_log_probs, "l_log_probs_old": l_log_probs,
                "h_advantages": h_adv, "l_advantages": l_adv, "h_returns": h_adv + h_values, "l_returns": l_adv + l_values}

    @staticmethod
    def _compute_gae(rewards, values, dones, gamma, lam):
        n = len(rewards); adv = torch.zeros_like(rewards); last_gae = 0.0
        for t in reversed(range(n)):
            next_val = values[t + 1] if t + 1 < n else 0.0
            delta = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
            last_gae = delta + gamma * lam * (1 - dones[t]) * last_gae
            adv[t] = last_gae
        return adv


class PPOTrainer:
    """Separate optimizers for Manager and Worker (hierarchical STAGE-Net model)."""
    def __init__(self, model, cfg, device):
        self.model = model; self.device = device
        pc = cfg["ppo"]
        self.lr = pc["learning_rate"]; self.gamma = pc["gamma"]; self.gae_lambda = pc["gae_lambda"]
        self.clip_eps = pc["clip_epsilon"]; self.ent_coef = pc["entropy_coef"]; self.val_coef = pc["value_loss_coef"]
        self.max_grad_norm = pc["max_grad_norm"]; self.n_epochs = pc["n_update_epochs"]
        self.batch_size = cfg["training"]["batch_size"]
        self.manager_opt = Adam(list(model.context_encoder.parameters()) + list(model.graph_attention.parameters()) +
                                 list(model.manager.parameters()), lr=self.lr, weight_decay=pc.get("weight_decay", 1e-5))
        self.worker_opt = Adam(model.worker.parameters(), lr=self.lr, weight_decay=pc.get("weight_decay", 1e-5))
        self.buffer = RolloutBuffer(capacity=cfg["training"]["replay_buffer_size"])

    def update(self, skip_manager=False):
        """skip_manager: when True, only the Worker is updated (used for the
        'Graph PPO (no_hierarchy)' ablation, where the Manager is bypassed --
        a faithful equivalent of ablation_runner.py's no_hierarchy handling,
        implemented at the training-loop level as in the real script)."""
        batch = self.buffer.to_tensors(self.device, self.gamma, self.gae_lambda)
        if batch is None: return {}
        n = batch["contexts"].size(0)
        metrics = {"h_policy_loss": 0., "l_policy_loss": 0., "h_value_loss": 0., "l_value_loss": 0., "h_entropy": 0., "l_entropy": 0.}
        count = 0
        for _ in range(self.n_epochs):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n - self.batch_size, self.batch_size):
                b = idx[start: start + self.batch_size]
                d = {k: v[b] if v.dim() > 0 and v.size(0) == n else v for k, v in batch.items()}
                state = self.model.encode_state(d["contexts"], d["node_features"], d["edge_index"], d["edge_attr"], d["n_edges"])
                ev = self.model.evaluate_actions(state, d["high_actions"], d["low_actions"])
                if not skip_manager:
                    h_adv = (d["h_advantages"] - d["h_advantages"].mean()) / (d["h_advantages"].std() + 1e-8)
                    h_ratio = torch.exp(ev["high_log_prob"] - d["h_log_probs_old"])
                    h_surr = torch.min(h_ratio * h_adv, h_ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * h_adv).mean()
                    h_vf = 0.5 * (ev["high_value"] - d["h_returns"]).pow(2).mean()
                    h_loss = -h_surr + self.val_coef * h_vf - self.ent_coef * ev["high_entropy"].mean()
                    self.manager_opt.zero_grad(); h_loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.manager_opt.step()
                    metrics["h_policy_loss"] += float(h_surr); metrics["h_value_loss"] += float(h_vf); metrics["h_entropy"] += float(ev["high_entropy"].mean())

                l_adv = (d["l_advantages"] - d["l_advantages"].mean()) / (d["l_advantages"].std() + 1e-8)
                state2 = self.model.encode_state(d["contexts"], d["node_features"], d["edge_index"], d["edge_attr"], d["n_edges"]).detach()
                ev2 = self.model.evaluate_actions(state2, d["high_actions"], d["low_actions"])
                l_ratio = torch.exp(ev2["low_log_prob"] - d["l_log_probs_old"])
                l_surr = torch.min(l_ratio * l_adv, l_ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * l_adv).mean()
                l_vf = 0.5 * (ev2["low_value"] - d["l_returns"]).pow(2).mean()
                l_loss = -l_surr + self.val_coef * l_vf - self.ent_coef * ev2["low_entropy"].mean()
                self.worker_opt.zero_grad(); l_loss.backward()
                nn.utils.clip_grad_norm_(self.model.worker.parameters(), self.max_grad_norm)
                self.worker_opt.step()
                metrics["l_policy_loss"] += float(l_surr); metrics["l_value_loss"] += float(l_vf); metrics["l_entropy"] += float(ev2["low_entropy"].mean())
                count += 1
        self.buffer.clear()
        return {k: v / count for k, v in metrics.items()} if count > 0 else metrics
print("RolloutBuffer, PPOTrainer loaded")'''))

cells.append(code('''# Baseline rollout buffers + PPO updates (verbatim from training/train_baselines.py)
class FlatBuffer:
    def __init__(self, capacity=8000): self.buf = []; self.cap = capacity
    def push(self, ctx, low_act, lp, val, reward, done):
        if len(self.buf) >= self.cap: self.buf.pop(0)
        self.buf.append((np.array(ctx), np.array(low_act), float(lp), float(val), float(reward), bool(done)))
    def clear(self): self.buf.clear()
    def __len__(self): return len(self.buf)
    def to_tensors(self, device, gamma=0.95, lam=0.95):
        n = len(self.buf)
        if n == 0: return None
        ctxs = torch.FloatTensor(np.stack([b[0] for b in self.buf])).to(device)
        acts = torch.LongTensor(np.stack([b[1] for b in self.buf])).to(device)
        lps_old = torch.FloatTensor([b[2] for b in self.buf]).to(device)
        vals = torch.FloatTensor([b[3] for b in self.buf]).to(device)
        rewards = torch.FloatTensor([b[4] for b in self.buf]).to(device)
        dones = torch.FloatTensor([float(b[5]) for b in self.buf]).to(device)
        adv = torch.zeros(n, device=device); g = 0.0
        for t in reversed(range(n)):
            nv = float(vals[t + 1]) if t + 1 < n else 0.0
            delta = rewards[t] + gamma * nv * (1 - dones[t]) - vals[t]
            g = delta + gamma * lam * (1 - dones[t]) * g
            adv[t] = g
        return ctxs, acts, lps_old, adv, adv + vals

class GraphBuffer:
    def __init__(self, capacity=8000): self.buf = []; self.cap = capacity
    def push(self, obs, low_act, lp, val, reward, done):
        self.buf.append((np.array(obs["context"]), np.array(obs["node_features"]), np.array(obs["edge_index"]),
                          np.array(obs["edge_attr"]), int(obs["n_edges"][0]), np.array(low_act), float(lp), float(val),
                          float(reward), bool(done)))
        if len(self.buf) > self.cap: self.buf.pop(0)
    def clear(self): self.buf.clear()
    def __len__(self): return len(self.buf)
    def to_tensors(self, device, gamma=0.95, lam=0.95):
        n = len(self.buf)
        if n == 0: return None
        ctxs = torch.FloatTensor(np.stack([b[0] for b in self.buf])).to(device)
        nf = torch.FloatTensor(np.stack([b[1] for b in self.buf])).to(device)
        ei = torch.LongTensor(self.buf[0][2]).to(device); ea = torch.FloatTensor(self.buf[0][3]).to(device)
        ne = torch.LongTensor([self.buf[0][4]]).to(device)
        acts = torch.LongTensor(np.stack([b[5] for b in self.buf])).to(device)
        lps_old = torch.FloatTensor([b[6] for b in self.buf]).to(device)
        vals = torch.FloatTensor([b[7] for b in self.buf]).to(device)
        rewards = torch.FloatTensor([b[8] for b in self.buf]).to(device)
        dones = torch.FloatTensor([float(b[9]) for b in self.buf]).to(device)
        adv = torch.zeros(n, device=device); g = 0.0
        for t in reversed(range(n)):
            nv = float(vals[t + 1]) if t + 1 < n else 0.0
            delta = rewards[t] + gamma * nv * (1 - dones[t]) - vals[t]
            g = delta + gamma * lam * (1 - dones[t]) * g
            adv[t] = g
        return ctxs, nf, ei, ea, ne, acts, lps_old, adv, adv + vals

def _ppo_update_flat(model, optimizer, buf, device, clip=0.2, ent_c=0.01, val_c=0.5, max_grad=1.0, epochs=4, batch=256):
    data = buf.to_tensors(device)
    if data is None: return {}
    ctxs, acts, lps_old, adv, returns = data
    n = ctxs.size(0); cnt = 0; metrics = dict(policy_loss=0., value_loss=0., entropy=0.)
    for _ in range(epochs):
        idx = torch.randperm(n, device=device)
        for s in range(0, n - batch, batch):
            b = idx[s:s + batch]
            lp_new, ent, val_new = model.evaluate_actions(ctxs[b], acts[b])
            norm_adv = (adv[b] - adv[b].mean()) / (adv[b].std() + 1e-8)
            ratio = torch.exp(lp_new - lps_old[b])
            surr = torch.min(ratio * norm_adv, ratio.clamp(1 - clip, 1 + clip) * norm_adv).mean()
            vf = 0.5 * (val_new - returns[b]).pow(2).mean()
            loss = -surr + val_c * vf - ent_c * ent.mean()
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad); optimizer.step()
            metrics["policy_loss"] += float(surr); metrics["value_loss"] += float(vf); metrics["entropy"] += float(ent.mean()); cnt += 1
    buf.clear()
    return {k: v / cnt for k, v in metrics.items()} if cnt else metrics

def _ppo_update_graph(model, optimizer, buf, device, clip=0.2, ent_c=0.01, val_c=0.5, max_grad=1.0, epochs=4, batch=256):
    data = buf.to_tensors(device)
    if data is None: return {}
    ctxs, nf, ei, ea, ne, acts, lps_old, adv, returns = data
    n = ctxs.size(0); cnt = 0; metrics = dict(policy_loss=0., value_loss=0., entropy=0.)
    for _ in range(epochs):
        idx = torch.randperm(n, device=device)
        for s in range(0, n - batch, batch):
            b = idx[s:s + batch]
            lp_new, ent, val_new = model.evaluate_actions(ctxs[b], nf[b], ei, ea, acts[b], ne)
            norm_adv = (adv[b] - adv[b].mean()) / (adv[b].std() + 1e-8)
            ratio = torch.exp(lp_new - lps_old[b])
            surr = torch.min(ratio * norm_adv, ratio.clamp(1 - clip, 1 + clip) * norm_adv).mean()
            vf = 0.5 * (val_new - returns[b]).pow(2).mean()
            loss = -surr + val_c * vf - ent_c * ent.mean()
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad); optimizer.step()
            metrics["policy_loss"] += float(surr); metrics["value_loss"] += float(vf); metrics["entropy"] += float(ent.mean()); cnt += 1
    buf.clear()
    return {k: v / cnt for k, v in metrics.items()} if cnt else metrics

def _run_flat(env, model, buf, device, warmup=False):
    obs, _ = env.reset(); done = False; total_r = total_e = total_c = 0.0
    while not done:
        ctx = torch.FloatTensor(obs["context"]).unsqueeze(0).to(device)
        with torch.no_grad():
            if warmup:
                act = env.action_space.sample()["low_level"]; lp = 0.0; val = 0.0
            else:
                acts_t, lp_t, val_t = model.select_action(ctx)
                act = acts_t[0].cpu().numpy(); lp = float(lp_t[0]); val = float(val_t[0])
        next_obs, r, term, trunc, info = env.step({"high_level": 13, "low_level": act})
        done = term or trunc
        if not warmup: buf.push(obs["context"], act, lp, val, r, done)
        obs = next_obs; total_r += r; total_e += info["energy_kwh"]; total_c += info["comfort_viol"]
    return total_r, total_e, total_c

def _run_graph(env, model, buf, device, warmup=False):
    obs, _ = env.reset(); done = False; total_r = total_e = total_c = 0.0
    while not done:
        def _t(x, dt=torch.float32): return torch.tensor(x, dtype=dt, device=device).unsqueeze(0)
        ctx = _t(obs["context"]); nf = _t(obs["node_features"])
        ei = torch.tensor(obs["edge_index"], dtype=torch.long, device=device)
        ea = _t(obs["edge_attr"]); ne = torch.tensor(obs["n_edges"], dtype=torch.long, device=device)
        with torch.no_grad():
            if warmup:
                act = env.action_space.sample()["low_level"]; lp = 0.0; val = 0.0
            else:
                acts_t, lp_t, val_t = model.select_action(ctx, nf, ei, ea, ne)
                act = acts_t[0].cpu().numpy(); lp = float(lp_t[0]); val = float(val_t[0])
        next_obs, r, term, trunc, info = env.step({"high_level": 13, "low_level": act})
        done = term or trunc
        if not warmup: buf.push(obs, act, lp, val, r, done)
        obs = next_obs; total_r += r; total_e += info["energy_kwh"]; total_c += info["comfort_viol"]
    return total_r, total_e, total_c

def _obs_to_tensors(obs, device):
    def _t(x, dtype=torch.float32): return torch.tensor(x, dtype=dtype, device=device).unsqueeze(0)
    return (_t(obs["context"]), _t(obs["node_features"]),
            torch.tensor(obs["edge_index"], dtype=torch.long, device=device),
            _t(obs["edge_attr"]), torch.tensor(obs["n_edges"], dtype=torch.long, device=device))
print("Baseline buffers + PPO update functions loaded")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 3d written. Total cells:", len(cells))
