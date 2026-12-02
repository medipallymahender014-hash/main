"""
Low-Level Policy Network (Worker) — PPO Actor-Critic with per-appliance heads.
Produces fine-grained device control every 5 minutes.
Input:  combined state + embedded high-level action (B, combined_dim + action_embed_dim = 224)
Output: 16 independent action distributions (each 3-class), shared value
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple, List


N_APPLIANCES = 16
N_ACTIONS    = 3    # OFF | LOW | FULL


class LowLevelPolicy(nn.Module):
    def __init__(
        self,
        input_dim:   int = 224,   # 192 state + 32 action embed
        hidden_dims: list = None,
        n_appliances: int = N_APPLIANCES,
        n_actions:    int = N_ACTIONS,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        self.n_appliances = n_appliances
        self.n_actions    = n_actions

        # Shared trunk
        layers = []
        in_d = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.LayerNorm(h)]
            in_d = h
        self.trunk = nn.Sequential(*layers)

        # Per-appliance actor heads (16 × Linear(64→3))
        self.actor_heads = nn.ModuleList([
            nn.Linear(in_d, n_actions) for _ in range(n_appliances)
        ])
        # Shared critic
        self.critic = nn.Linear(in_d, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, worker_input: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Returns (list_of_logits, value).
        list_of_logits: list of (B, 3) tensors, one per appliance
        value: (B,)
        """
        h = self.trunk(worker_input)
        logits = [head(h) for head in self.actor_heads]
        value  = self.critic(h).squeeze(-1)
        return logits, value

    def select_action(self, worker_input: torch.Tensor, deterministic: bool = False
                      ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            actions   : (B, n_appliances) int64
            log_probs : (B,) sum of per-appliance log-probs
            value     : (B,)
        """
        logits_list, value = self.forward(worker_input)
        actions, log_probs = [], []
        for logits in logits_list:
            dist = Categorical(logits=logits)
            a    = logits.argmax(dim=-1) if deterministic else dist.sample()
            actions.append(a)
            log_probs.append(dist.log_prob(a))

        actions   = torch.stack(actions,   dim=-1)   # (B, 16)
        log_probs = torch.stack(log_probs, dim=-1).sum(dim=-1)  # (B,)
        return actions, log_probs, value

    def evaluate_actions(self, worker_input: torch.Tensor, actions: torch.Tensor
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        actions: (B, n_appliances)
        Returns (log_prob_sum, entropy_sum, value).
        """
        logits_list, value = self.forward(worker_input)
        log_probs, entropies = [], []
        for i, logits in enumerate(logits_list):
            dist = Categorical(logits=logits)
            log_probs.append(dist.log_prob(actions[:, i]))
            entropies.append(dist.entropy())

        log_prob_sum = torch.stack(log_probs,  dim=-1).sum(dim=-1)
        entropy_sum  = torch.stack(entropies,  dim=-1).sum(dim=-1)
        return log_prob_sum, entropy_sum, value
