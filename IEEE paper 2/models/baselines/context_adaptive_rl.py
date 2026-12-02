"""
Baseline 3: Context-Adaptive Edge RL.
PPO with richer contextual features + attention over time, but no graph, no hierarchy.
Expected accuracy: ~92.58%
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple, Dict, List


N_APPLIANCES = 16
N_ACTIONS    = 3


class TemporalAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(x, x, x)
        return self.norm(x + out)[:, -1, :]   # take last timestep after attention


class ContextAdaptivePolicy(nn.Module):
    """
    GRU + temporal self-attention + MLP actor-critic.
    Context-aware but no device-interaction graph.
    """

    def __init__(self, context_dim: int = 11, hidden_dim: int = 128):
        super().__init__()
        self.proj  = nn.Linear(context_dim, hidden_dim)
        self.gru   = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.attn  = TemporalAttention(hidden_dim, n_heads=4)
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128), nn.ReLU(), nn.LayerNorm(128),
            nn.Linear(128, 64),             nn.ReLU(), nn.LayerNorm(64),
        )
        self.actor_heads = nn.ModuleList([nn.Linear(64, N_ACTIONS) for _ in range(N_APPLIANCES)])
        self.critic      = nn.Linear(64, 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 0.01)
                nn.init.zeros_(m.bias)

    def _encode(self, context: torch.Tensor) -> torch.Tensor:
        x    = F.elu(self.proj(context))       # (B, T, H)
        seq, h = self.gru(x)
        gru_out = h[-1]                         # (B, H)
        att_out = self.attn(seq)                # (B, H) — last timestep after attention
        combined = torch.cat([gru_out, att_out], dim=-1)  # (B, 2H)
        return self.trunk(combined)             # (B, 64)

    def forward(self, context: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        h = self._encode(context)
        return [head(h) for head in self.actor_heads], self.critic(h).squeeze(-1)

    def select_action(self, context: torch.Tensor, deterministic: bool = False
                      ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_list, value = self.forward(context)
        actions, log_probs = [], []
        for logits in logits_list:
            dist = Categorical(logits=logits)
            a    = logits.argmax(-1) if deterministic else dist.sample()
            actions.append(a); log_probs.append(dist.log_prob(a))
        actions   = torch.stack(actions,   dim=-1)
        log_probs = torch.stack(log_probs, dim=-1).sum(-1)
        return actions, log_probs, value

    def evaluate_actions(self, context, actions):
        logits_list, value = self.forward(context)
        lps, ents = [], []
        for i, logits in enumerate(logits_list):
            dist = Categorical(logits=logits)
            lps.append(dist.log_prob(actions[:, i]))
            ents.append(dist.entropy())
        return torch.stack(lps, -1).sum(-1), torch.stack(ents, -1).sum(-1), value

    def select_action_numpy(self, obs: Dict) -> Dict:
        ctx = torch.FloatTensor(obs["context"]).unsqueeze(0)
        with torch.no_grad():
            actions, _, _ = self.select_action(ctx)
        return {"high_level": 13, "low_level": actions[0].numpy()}
