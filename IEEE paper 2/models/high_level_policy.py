"""
High-Level Policy Network (Manager) — PPO Actor-Critic.
Selects global energy directives every 60 minutes.
Input:  combined state (B, combined_dim=192)
Output: action logits (B, n_actions=27), value (B, 1)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple


class HighLevelPolicy(nn.Module):
    def __init__(
        self,
        input_dim:      int = 192,
        hidden_dims:    list = None,
        n_actions:      int = 27,
        action_embed_dim: int = 32,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        # Shared trunk
        layers = []
        in_d = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.LayerNorm(h)]
            in_d = h
        self.trunk = nn.Sequential(*layers)

        # Actor and critic heads
        self.actor  = nn.Linear(in_d, n_actions)
        self.critic = nn.Linear(in_d, 1)

        # Action embedding (for passing to Worker)
        self.action_embed = nn.Embedding(n_actions, action_embed_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (logits, value)."""
        h     = self.trunk(state)
        return self.actor(h), self.critic(h)

    def select_action(self, state: torch.Tensor, deterministic: bool = False
                      ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (action, log_prob, value).
        action: (B,) int64
        """
        logits, value = self.forward(state)
        dist = Categorical(logits=logits)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value.squeeze(-1)

    def evaluate_actions(self, state: torch.Tensor, action: torch.Tensor
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Used during PPO update. Returns (log_prob, entropy, value)."""
        logits, value = self.forward(state)
        dist     = Categorical(logits=logits)
        log_prob = dist.log_prob(action)
        entropy  = dist.entropy()
        return log_prob, entropy, value.squeeze(-1)

    def embed_action(self, action: torch.Tensor) -> torch.Tensor:
        """Embed high-level action for Worker input. Returns (B, action_embed_dim)."""
        return self.action_embed(action.long())

    @staticmethod
    def decode_action(action: int) -> dict:
        """Decode flat action index to named modes."""
        return {
            "budget_mode": action % 3,          # 0=conservative,1=normal,2=aggressive
            "op_mode":     (action // 3) % 3,   # 0=eco,1=balanced,2=comfort
            "prio_tier":   (action // 9) % 3,   # 0=low,1=med,2=high
        }
