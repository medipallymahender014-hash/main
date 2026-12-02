"""
Baseline 4: Graph-Aware Edge Learning.
GAT + flat RL (no hierarchical policy decomposition).
Expected accuracy: ~94.91%
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple, Dict, List, Optional

from models.contextual_input import ContextualInputModule
from models.graph_attention  import GraphAttentionModule


N_APPLIANCES = 16
N_ACTIONS    = 3


class GraphAwarePolicy(nn.Module):
    """
    Context encoder + GAT + flat single-level PPO actor-critic.
    Has graph intelligence but lacks hierarchical decomposition.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        mc = cfg["model"]
        self.ctx_enc = ContextualInputModule(
            mc["context_input_dim"], mc["context_hidden_dim"], mc["context_output_dim"]
        )
        self.gat = GraphAttentionModule(
            mc["gat_node_dim"], mc["gat_hidden_dim"], mc["gat_output_dim"],
            mc["gat_heads"], mc["gat_dropout"],
        )
        combined = mc["combined_dim"]
        self.trunk = nn.Sequential(
            nn.Linear(combined, 128), nn.ReLU(), nn.LayerNorm(128),
            nn.Linear(128, 64),       nn.ReLU(), nn.LayerNorm(64),
        )
        self.actor_heads = nn.ModuleList([nn.Linear(64, N_ACTIONS) for _ in range(N_APPLIANCES)])
        self.critic      = nn.Linear(64, 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 0.01)
                nn.init.zeros_(m.bias)

    def _encode(self, context, node_features, edge_index, edge_attr,
                n_edges: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = context.size(0)
        ctx_emb = self.ctx_enc(context)

        if node_features.dim() == 3:
            N  = node_features.size(1)
            xf = node_features.reshape(B * N, -1)
            bt = torch.arange(B, device=context.device).repeat_interleave(N)
            ne = int(n_edges[0].item()) if n_edges is not None else edge_index.size(1)
            ei = edge_index[:, :ne]
            # Batch offset
            offsets = (torch.arange(B, device=context.device) * N).unsqueeze(-1)
            ei_b = (ei.unsqueeze(0) + offsets.unsqueeze(1)).reshape(2, -1)
            graph_emb = self.gat(xf, ei_b, edge_attr, bt)
        else:
            graph_emb = self.gat(node_features, edge_index, edge_attr)
            graph_emb = graph_emb.expand(B, -1)

        state = torch.cat([ctx_emb, graph_emb], dim=-1)
        return self.trunk(state)

    def forward(self, context, node_features, edge_index, edge_attr, n_edges=None
                ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        h = self._encode(context, node_features, edge_index, edge_attr, n_edges)
        return [head(h) for head in self.actor_heads], self.critic(h).squeeze(-1)

    def select_action(self, context, node_features, edge_index, edge_attr,
                      n_edges=None, deterministic=False):
        logits_list, value = self.forward(context, node_features, edge_index, edge_attr, n_edges)
        actions, log_probs = [], []
        for logits in logits_list:
            dist = Categorical(logits=logits)
            a    = logits.argmax(-1) if deterministic else dist.sample()
            actions.append(a); log_probs.append(dist.log_prob(a))
        actions   = torch.stack(actions,   dim=-1)
        log_probs = torch.stack(log_probs, dim=-1).sum(-1)
        return actions, log_probs, value

    def evaluate_actions(self, context, node_features, edge_index, edge_attr, actions, n_edges=None):
        logits_list, value = self.forward(context, node_features, edge_index, edge_attr, n_edges)
        lps, ents = [], []
        for i, logits in enumerate(logits_list):
            dist = Categorical(logits=logits)
            lps.append(dist.log_prob(actions[:, i]))
            ents.append(dist.entropy())
        return torch.stack(lps, -1).sum(-1), torch.stack(ents, -1).sum(-1), value

    def select_action_numpy(self, obs: Dict) -> Dict:
        def _t(x): return torch.FloatTensor(x).unsqueeze(0)
        ne = torch.LongTensor(obs["n_edges"])
        with torch.no_grad():
            actions, _, _ = self.select_action(
                _t(obs["context"]), _t(obs["node_features"]),
                torch.LongTensor(obs["edge_index"]),
                torch.FloatTensor(obs["edge_attr"]), ne,
            )
        return {"high_level": 13, "low_level": actions[0].numpy()}
