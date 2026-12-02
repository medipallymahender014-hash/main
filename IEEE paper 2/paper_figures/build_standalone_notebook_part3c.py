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
cells.append(md("## 8. Real Policy Networks (verbatim from `models/high_level_policy.py`, "
                 "`models/low_level_policy.py`, `models/ecog_hrlnet.py`)"))
cells.append(code('''class HighLevelPolicy(nn.Module):
    """Manager -- PPO Actor-Critic. Selects global energy directives every 60 min."""
    def __init__(self, input_dim=192, hidden_dims=None, n_actions=27, action_embed_dim=32):
        super().__init__()
        if hidden_dims is None: hidden_dims = [128, 64]
        layers, in_d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.LayerNorm(h)]; in_d = h
        self.trunk = nn.Sequential(*layers)
        self.actor = nn.Linear(in_d, n_actions)
        self.critic = nn.Linear(in_d, 1)
        self.action_embed = nn.Embedding(n_actions, action_embed_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01); nn.init.zeros_(m.bias)

    def forward(self, state):
        h = self.trunk(state)
        return self.actor(h), self.critic(h)

    def select_action(self, state, deterministic=False):
        logits, value = self.forward(state)
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value.squeeze(-1)

    def evaluate_actions(self, state, action):
        logits, value = self.forward(state)
        dist = Categorical(logits=logits)
        return dist.log_prob(action), dist.entropy(), value.squeeze(-1)

    def embed_action(self, action):
        return self.action_embed(action.long())


class LowLevelPolicy(nn.Module):
    """Worker -- PPO Actor-Critic with per-appliance heads. Fine-grained control every 5 min."""
    def __init__(self, input_dim=224, hidden_dims=None, n_appliances=16, n_actions=3):
        super().__init__()
        if hidden_dims is None: hidden_dims = [128, 64]
        self.n_appliances, self.n_actions = n_appliances, n_actions
        layers, in_d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.LayerNorm(h)]; in_d = h
        self.trunk = nn.Sequential(*layers)
        self.actor_heads = nn.ModuleList([nn.Linear(in_d, n_actions) for _ in range(n_appliances)])
        self.critic = nn.Linear(in_d, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01); nn.init.zeros_(m.bias)

    def forward(self, worker_input):
        h = self.trunk(worker_input)
        return [head(h) for head in self.actor_heads], self.critic(h).squeeze(-1)

    def select_action(self, worker_input, deterministic=False):
        logits_list, value = self.forward(worker_input)
        actions, log_probs = [], []
        for logits in logits_list:
            dist = Categorical(logits=logits)
            a = logits.argmax(dim=-1) if deterministic else dist.sample()
            actions.append(a); log_probs.append(dist.log_prob(a))
        return torch.stack(actions, -1), torch.stack(log_probs, -1).sum(-1), value

    def evaluate_actions(self, worker_input, actions):
        logits_list, value = self.forward(worker_input)
        log_probs, entropies = [], []
        for i, logits in enumerate(logits_list):
            dist = Categorical(logits=logits)
            log_probs.append(dist.log_prob(actions[:, i])); entropies.append(dist.entropy())
        return torch.stack(log_probs, -1).sum(-1), torch.stack(entropies, -1).sum(-1), value
print("HighLevelPolicy, LowLevelPolicy loaded")'''))

cells.append(code('''class ECOGHRLNet(nn.Module):
    """STAGE-Net proposed model (class name ECOGHRLNet in the real codebase).
    Combines ContextualInputModule + GraphAttentionModule + HighLevelPolicy + LowLevelPolicy.
    Real fusion for THIS (PPO) path is plain concatenation -- no gate (verbatim from
    models/ecog_hrlnet.py; the gate only exists on Path A\'s UCIClassifier above)."""
    def __init__(self, cfg: dict, ablation: str = "full"):
        super().__init__()
        mc = cfg["model"]
        self.ablation = ablation
        ctx_out = mc["context_output_dim"]; gat_out = mc["gat_output_dim"]; aemb_dim = mc["action_embed_dim"]

        if ablation == "no_context":
            self.context_encoder = nn.Sequential(nn.Flatten(start_dim=1),
                nn.Linear(mc["context_input_dim"] * 60, ctx_out), nn.ReLU())
            self._ctx_is_mlp = True
        else:
            self.context_encoder = ContextualInputModule(mc["context_input_dim"], mc["context_hidden_dim"], ctx_out)
            self._ctx_is_mlp = False

        if ablation == "no_graph":
            self.graph_attention = nn.Sequential(nn.Linear(mc["gat_node_dim"], gat_out), nn.ReLU())
            self._gat_is_mlp = True
        else:
            self.graph_attention = GraphAttentionModule(mc["gat_node_dim"], mc["gat_hidden_dim"], gat_out,
                                                          mc["gat_heads"], mc["gat_dropout"])
            self._gat_is_mlp = False

        combined_dim = ctx_out + gat_out
        self.combined_dim = combined_dim
        self.manager = HighLevelPolicy(combined_dim, mc["manager_hidden"], mc["n_high_actions"], aemb_dim)
        worker_input_dim = combined_dim + aemb_dim
        self.worker = LowLevelPolicy(worker_input_dim, mc["worker_hidden"], 16, mc["n_low_actions"])

    def encode_state(self, context, node_features, edge_index, edge_attr, n_edges=None):
        B = context.size(0)
        ctx_emb = self.context_encoder(context)
        if self._gat_is_mlp:
            nf_mean = node_features.mean(dim=1) if node_features.dim() == 3 else node_features.mean(dim=0, keepdim=True).expand(B, -1)
            graph_emb = self.graph_attention(nf_mean)
        else:
            if node_features.dim() == 3:
                N = node_features.size(1)
                x_flat = node_features.reshape(B * N, -1)
                batch = torch.arange(B, device=context.device).repeat_interleave(N)
                ei = edge_index.clone()
                if n_edges is not None:
                    ne = int(n_edges[0].item()) if n_edges.dim() > 0 else int(n_edges.item())
                    ei = ei[:, :ne]
                ei_batched = self._batch_edge_index(ei, N, B, context.device)
                graph_emb = self.graph_attention(x_flat, ei_batched, edge_attr, batch)
            else:
                graph_emb = self.graph_attention(node_features, edge_index, edge_attr).expand(B, -1)
        return torch.cat([ctx_emb, graph_emb], dim=-1)

    def select_action(self, context, node_features, edge_index, edge_attr, n_edges=None,
                       high_action=None, deterministic=False):
        state = self.encode_state(context, node_features, edge_index, edge_attr, n_edges)
        if high_action is None:
            h_act, h_lp, h_val = self.manager.select_action(state, deterministic)
        else:
            h_act = high_action
            _, h_lp, h_val = self.manager.evaluate_actions(state, h_act)
        h_emb = self.manager.embed_action(h_act)
        w_input = torch.cat([state, h_emb], dim=-1)
        l_act, l_lp, l_val = self.worker.select_action(w_input, deterministic)
        return {"high_action": h_act, "low_actions": l_act, "high_log_prob": h_lp, "low_log_prob": l_lp,
                "high_value": h_val, "low_value": l_val, "state": state}

    def evaluate_actions(self, state, high_actions, low_actions):
        h_lp, h_ent, h_val = self.manager.evaluate_actions(state, high_actions)
        h_emb = self.manager.embed_action(high_actions)
        w_input = torch.cat([state, h_emb], dim=-1)
        l_lp, l_ent, l_val = self.worker.evaluate_actions(w_input, low_actions)
        return {"high_log_prob": h_lp, "high_entropy": h_ent, "high_value": h_val,
                "low_log_prob": l_lp, "low_entropy": l_ent, "low_value": l_val}

    @staticmethod
    def _batch_edge_index(edge_index, N, B, device):
        offsets = torch.arange(B, device=device).unsqueeze(-1) * N
        repeated = edge_index.unsqueeze(0).expand(B, -1, -1)
        batched = repeated + offsets.unsqueeze(1)
        return batched.reshape(2, -1)
print("ECOGHRLNet (STAGE-Net) loaded")'''))

# ============================================================================
cells.append(md("## 9. Real Baseline RL Policies (verbatim from `models/baselines/*.py`)"))
cells.append(code('''class RuleBasedController:
    """Priority-based rule controller -- no learning."""
    _RULES = {
        0: {"peak_off": False, "offpeak_on": False, "comfort_critical": True},
        1: {"peak_off": False, "offpeak_on": False, "comfort_critical": True},
        2: {"peak_off": True, "offpeak_on": True, "comfort_critical": False},
        3: {"peak_off": True, "offpeak_on": True, "comfort_critical": False},
        4: {"peak_off": False, "offpeak_on": False, "comfort_critical": True},
        5: {"peak_off": True, "offpeak_on": True, "comfort_critical": False},
        6: {"peak_off": True, "offpeak_on": True, "comfort_critical": False},
        7: {"peak_off": False, "offpeak_on": False, "comfort_critical": False},
        8: {"peak_off": False, "offpeak_on": False, "comfort_critical": False},
        9: {"peak_off": True, "offpeak_on": False, "comfort_critical": True},
        10: {"peak_off": True, "offpeak_on": False, "comfort_critical": False},
        11: {"peak_off": True, "offpeak_on": False, "comfort_critical": False},
        12: {"peak_off": False, "offpeak_on": False, "comfort_critical": True},
        13: {"peak_off": True, "offpeak_on": True, "comfort_critical": False},
        14: {"peak_off": False, "offpeak_on": False, "comfort_critical": True},
        15: {"peak_off": True, "offpeak_on": False, "comfort_critical": False},
    }

    def select_action(self, obs, timestep):
        hour = (timestep * 5) // 60
        is_peak = 17 <= hour < 21
        is_offp = 0 <= hour < 6
        context = obs.get("context", np.zeros((60, 11)))
        occ_val = float(context[-1, 4]) if context.shape[1] > 4 else 0.5
        low_actions = np.zeros(16, dtype=np.int32)
        for i, rule in self._RULES.items():
            if rule["comfort_critical"]:
                low_actions[i] = (2 if occ_val > 0.3 else 0) if i == 0 else 2
            elif is_peak and rule["peak_off"]:
                low_actions[i] = 0
            elif is_offp and rule["offpeak_on"]:
                low_actions[i] = 2
            else:
                low_actions[i] = 1
        return {"high_level": 13, "low_level": low_actions}

    def select_action_numpy(self, obs):
        ctx = obs.get("context", np.zeros((60, 11)))
        frac = float(ctx[-1, -1]) if ctx.shape[1] > 10 else 0.0
        return self.select_action(obs, int(frac * 288))


class FlatRLPolicy(nn.Module):
    """Single flat PPO policy: GRU context encoder + MLP -> per-appliance actions."""
    def __init__(self, context_dim=11, hidden_dim=256):
        super().__init__()
        self.gru = nn.GRU(context_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.trunk = nn.Sequential(nn.Linear(hidden_dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.actor_heads = nn.ModuleList([nn.Linear(64, 3) for _ in range(16)])
        self.critic = nn.Linear(64, 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 0.01); nn.init.zeros_(m.bias)

    def forward(self, context):
        _, h = self.gru(context)
        h = self.trunk(h[-1])
        return [head(h) for head in self.actor_heads], self.critic(h).squeeze(-1)

    def select_action(self, context, deterministic=False):
        logits_list, value = self.forward(context)
        actions, log_probs = [], []
        for logits in logits_list:
            dist = Categorical(logits=logits)
            a = logits.argmax(-1) if deterministic else dist.sample()
            actions.append(a); log_probs.append(dist.log_prob(a))
        return torch.stack(actions, -1), torch.stack(log_probs, -1).sum(-1), value

    def evaluate_actions(self, context, actions):
        logits_list, value = self.forward(context)
        lps, ents = [], []
        for i, logits in enumerate(logits_list):
            dist = Categorical(logits=logits)
            lps.append(dist.log_prob(actions[:, i])); ents.append(dist.entropy())
        return torch.stack(lps, -1).sum(-1), torch.stack(ents, -1).sum(-1), value

    def select_action_numpy(self, obs):
        ctx = torch.FloatTensor(obs["context"]).unsqueeze(0)
        with torch.no_grad():
            actions, _, _ = self.select_action(ctx, deterministic=False)
        return {"high_level": 13, "low_level": actions[0].numpy()}


class TemporalAttention(nn.Module):
    def __init__(self, dim, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return self.norm(x + out)[:, -1, :]


class ContextAdaptivePolicy(nn.Module):
    """GRU + temporal self-attention + MLP actor-critic. Context-aware, no device graph."""
    def __init__(self, context_dim=11, hidden_dim=128):
        super().__init__()
        self.proj = nn.Linear(context_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.attn = TemporalAttention(hidden_dim, n_heads=4)
        self.trunk = nn.Sequential(nn.Linear(hidden_dim * 2, 128), nn.ReLU(), nn.LayerNorm(128),
                                    nn.Linear(128, 64), nn.ReLU(), nn.LayerNorm(64))
        self.actor_heads = nn.ModuleList([nn.Linear(64, 3) for _ in range(16)])
        self.critic = nn.Linear(64, 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 0.01); nn.init.zeros_(m.bias)

    def _encode(self, context):
        x = F.elu(self.proj(context))
        seq, h = self.gru(x)
        combined = torch.cat([h[-1], self.attn(seq)], dim=-1)
        return self.trunk(combined)

    def forward(self, context):
        h = self._encode(context)
        return [head(h) for head in self.actor_heads], self.critic(h).squeeze(-1)

    def select_action(self, context, deterministic=False):
        logits_list, value = self.forward(context)
        actions, log_probs = [], []
        for logits in logits_list:
            dist = Categorical(logits=logits)
            a = logits.argmax(-1) if deterministic else dist.sample()
            actions.append(a); log_probs.append(dist.log_prob(a))
        return torch.stack(actions, -1), torch.stack(log_probs, -1).sum(-1), value

    def evaluate_actions(self, context, actions):
        logits_list, value = self.forward(context)
        lps, ents = [], []
        for i, logits in enumerate(logits_list):
            dist = Categorical(logits=logits)
            lps.append(dist.log_prob(actions[:, i])); ents.append(dist.entropy())
        return torch.stack(lps, -1).sum(-1), torch.stack(ents, -1).sum(-1), value

    def select_action_numpy(self, obs):
        ctx = torch.FloatTensor(obs["context"]).unsqueeze(0)
        with torch.no_grad():
            actions, _, _ = self.select_action(ctx)
        return {"high_level": 13, "low_level": actions[0].numpy()}


class GraphAwarePolicy(nn.Module):
    """Context encoder + GAT + flat single-level PPO actor-critic (no hierarchy)."""
    def __init__(self, cfg):
        super().__init__()
        mc = cfg["model"]
        self.ctx_enc = ContextualInputModule(mc["context_input_dim"], mc["context_hidden_dim"], mc["context_output_dim"])
        self.gat = GraphAttentionModule(mc["gat_node_dim"], mc["gat_hidden_dim"], mc["gat_output_dim"], mc["gat_heads"], mc["gat_dropout"])
        combined = mc["combined_dim"]
        self.trunk = nn.Sequential(nn.Linear(combined, 128), nn.ReLU(), nn.LayerNorm(128),
                                    nn.Linear(128, 64), nn.ReLU(), nn.LayerNorm(64))
        self.actor_heads = nn.ModuleList([nn.Linear(64, 3) for _ in range(16)])
        self.critic = nn.Linear(64, 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 0.01); nn.init.zeros_(m.bias)

    def _encode(self, context, node_features, edge_index, edge_attr, n_edges=None):
        B = context.size(0)
        ctx_emb = self.ctx_enc(context)
        if node_features.dim() == 3:
            N = node_features.size(1)
            xf = node_features.reshape(B * N, -1)
            bt = torch.arange(B, device=context.device).repeat_interleave(N)
            ne = int(n_edges[0].item()) if n_edges is not None else edge_index.size(1)
            ei = edge_index[:, :ne]
            offsets = (torch.arange(B, device=context.device) * N).unsqueeze(-1)
            ei_b = (ei.unsqueeze(0) + offsets.unsqueeze(1)).reshape(2, -1)
            graph_emb = self.gat(xf, ei_b, edge_attr, bt)
        else:
            graph_emb = self.gat(node_features, edge_index, edge_attr).expand(B, -1)
        return self.trunk(torch.cat([ctx_emb, graph_emb], dim=-1))

    def forward(self, context, node_features, edge_index, edge_attr, n_edges=None):
        h = self._encode(context, node_features, edge_index, edge_attr, n_edges)
        return [head(h) for head in self.actor_heads], self.critic(h).squeeze(-1)

    def select_action(self, context, node_features, edge_index, edge_attr, n_edges=None, deterministic=False):
        logits_list, value = self.forward(context, node_features, edge_index, edge_attr, n_edges)
        actions, log_probs = [], []
        for logits in logits_list:
            dist = Categorical(logits=logits)
            a = logits.argmax(-1) if deterministic else dist.sample()
            actions.append(a); log_probs.append(dist.log_prob(a))
        return torch.stack(actions, -1), torch.stack(log_probs, -1).sum(-1), value

    def evaluate_actions(self, context, node_features, edge_index, edge_attr, actions, n_edges=None):
        logits_list, value = self.forward(context, node_features, edge_index, edge_attr, n_edges)
        lps, ents = [], []
        for i, logits in enumerate(logits_list):
            dist = Categorical(logits=logits)
            lps.append(dist.log_prob(actions[:, i])); ents.append(dist.entropy())
        return torch.stack(lps, -1).sum(-1), torch.stack(ents, -1).sum(-1), value

    def select_action_numpy(self, obs):
        def _t(x): return torch.FloatTensor(x).unsqueeze(0)
        ne = torch.LongTensor(obs["n_edges"])
        with torch.no_grad():
            actions, _, _ = self.select_action(_t(obs["context"]), _t(obs["node_features"]),
                torch.LongTensor(obs["edge_index"]), torch.FloatTensor(obs["edge_attr"]), ne)
        return {"high_level": 13, "low_level": actions[0].numpy()}
print("RuleBasedController, FlatRLPolicy, ContextAdaptivePolicy, GraphAwarePolicy loaded")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 3c written. Total cells:", len(cells))
