"""
Baseline 2: Flat Edge Reinforcement Learning.
Single PPO policy with context but no graph, no hierarchy.
Expected accuracy: ~90.43%
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple, Dict, List


N_APPLIANCES = 16
N_ACTIONS    = 3
CONTEXT_DIM  = 11
HISTORY_WIN  = 60


class FlatRLPolicy(nn.Module):
    """Single flat PPO policy: GRU context encoder + MLP → per-appliance actions."""

    def __init__(self, context_dim: int = CONTEXT_DIM, hidden_dim: int = 256):
        super().__init__()
        self.gru  = nn.GRU(context_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.ReLU(),
            nn.Linear(128, 64),         nn.ReLU(),
        )
        self.actor_heads = nn.ModuleList([nn.Linear(64, N_ACTIONS) for _ in range(N_APPLIANCES)])
        self.critic      = nn.Linear(64, 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, context: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """context: (B, T, F). Returns (list_of_logits, value)."""
        _, h = self.gru(context)
        h    = self.trunk(h[-1])
        logits = [head(h) for head in self.actor_heads]
        return logits, self.critic(h).squeeze(-1)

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

    def evaluate_actions(self, context: torch.Tensor, actions: torch.Tensor
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
            actions, _, _ = self.select_action(ctx, deterministic=False)
        return {"high_level": 13, "low_level": actions[0].numpy()}
