"""
PPO Trainer with separate optimizers for Manager and Worker.
Implements rollout buffer collection and multi-epoch PPO updates.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam


@dataclass
class Transition:
    context:       np.ndarray   # (T, F)
    node_features: np.ndarray   # (N, node_dim)
    edge_index:    np.ndarray   # (2, E)
    edge_attr:     np.ndarray   # (E, 8)
    n_edges:       int
    high_action:   int
    low_actions:   np.ndarray   # (16,)
    high_log_prob: float
    low_log_prob:  float
    high_value:    float
    low_value:     float
    reward:        float
    done:          bool


class RolloutBuffer:
    def __init__(self, capacity: int = 10_000):
        self.capacity = capacity
        self.buffer: List[Transition] = []
        self._ptr = 0

    def push(self, t: Transition) -> None:
        if len(self.buffer) < self.capacity:
            self.buffer.append(t)
        else:
            self.buffer[self._ptr % self.capacity] = t
        self._ptr += 1

    def __len__(self) -> int:
        return len(self.buffer)

    def clear(self) -> None:
        self.buffer.clear()
        self._ptr = 0

    def to_tensors(self, device: torch.device, gamma: float = 0.95,
                   gae_lambda: float = 0.95):
        """Convert buffer to batched tensors with GAE advantage computation."""
        n = len(self.buffer)
        if n == 0:
            return None

        contexts      = torch.FloatTensor(np.stack([t.context      for t in self.buffer])).to(device)
        node_feats    = torch.FloatTensor(np.stack([t.node_features for t in self.buffer])).to(device)
        high_actions  = torch.LongTensor( [t.high_action           for t in self.buffer]).to(device)
        low_actions   = torch.LongTensor( np.stack([t.low_actions  for t in self.buffer])).to(device)
        h_log_probs   = torch.FloatTensor([t.high_log_prob         for t in self.buffer]).to(device)
        l_log_probs   = torch.FloatTensor([t.low_log_prob          for t in self.buffer]).to(device)
        h_values      = torch.FloatTensor([t.high_value            for t in self.buffer]).to(device)
        l_values      = torch.FloatTensor([t.low_value             for t in self.buffer]).to(device)
        rewards       = torch.FloatTensor([t.reward                for t in self.buffer]).to(device)
        dones         = torch.FloatTensor([float(t.done)           for t in self.buffer]).to(device)

        # Use the edge structure from the first transition
        edge_index = torch.LongTensor(self.buffer[0].edge_index).to(device)
        edge_attr  = torch.FloatTensor(self.buffer[0].edge_attr).to(device)
        n_edges    = torch.LongTensor([self.buffer[0].n_edges]).to(device)

        # GAE advantages for high-level and low-level separately
        h_adv = self._compute_gae(rewards, h_values, dones, gamma, gae_lambda)
        l_adv = self._compute_gae(rewards, l_values, dones, gamma, gae_lambda)

        return {
            "contexts":       contexts,
            "node_features":  node_feats,
            "edge_index":     edge_index,
            "edge_attr":      edge_attr,
            "n_edges":        n_edges,
            "high_actions":   high_actions,
            "low_actions":    low_actions,
            "h_log_probs_old": h_log_probs,
            "l_log_probs_old": l_log_probs,
            "h_advantages":   h_adv,
            "l_advantages":   l_adv,
            "h_returns":      h_adv + h_values,
            "l_returns":      l_adv + l_values,
        }

    @staticmethod
    def _compute_gae(rewards, values, dones, gamma, lam) -> torch.Tensor:
        n = len(rewards)
        adv = torch.zeros_like(rewards)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_val = values[t + 1] if t + 1 < n else 0.0
            delta    = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
            last_gae = delta + gamma * lam * (1 - dones[t]) * last_gae
            adv[t]   = last_gae
        return adv


class PPOTrainer:
    def __init__(self, model, cfg: dict, device: torch.device):
        self.model  = model
        self.device = device
        pc = cfg["ppo"]

        self.lr            = pc["learning_rate"]
        self.gamma         = pc["gamma"]
        self.gae_lambda    = pc["gae_lambda"]
        self.clip_eps      = pc["clip_epsilon"]
        self.ent_coef      = pc["entropy_coef"]
        self.val_coef      = pc["value_loss_coef"]
        self.max_grad_norm = pc["max_grad_norm"]
        self.n_epochs      = pc["n_update_epochs"]
        self.batch_size    = cfg["training"]["batch_size"]

        self.manager_opt = Adam(
            list(model.context_encoder.parameters()) +
            list(model.graph_attention.parameters()) +
            list(model.manager.parameters()),
            lr=self.lr, weight_decay=cfg["ppo"].get("weight_decay", 1e-5),
        )
        self.worker_opt = Adam(
            model.worker.parameters(),
            lr=self.lr, weight_decay=cfg["ppo"].get("weight_decay", 1e-5),
        )

        self.buffer = RolloutBuffer(capacity=cfg["training"]["replay_buffer_size"])

    def update(self) -> Dict[str, float]:
        """Run PPO update on collected rollout. Returns loss dict."""
        batch = self.buffer.to_tensors(self.device, self.gamma, self.gae_lambda)
        if batch is None:
            return {}

        n = batch["contexts"].size(0)
        metrics = {"h_policy_loss": 0., "l_policy_loss": 0.,
                   "h_value_loss": 0.,  "l_value_loss": 0.,
                   "h_entropy": 0.,     "l_entropy": 0.}
        count = 0

        for _ in range(self.n_epochs):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n - self.batch_size, self.batch_size):
                b = idx[start: start + self.batch_size]
                d = {k: v[b] if v.dim() > 0 and v.size(0) == n else v
                     for k, v in batch.items()}

                # Encode state
                state = self.model.encode_state(
                    d["contexts"], d["node_features"],
                    d["edge_index"], d["edge_attr"], d["n_edges"],
                )

                # Evaluate actions
                ev = self.model.evaluate_actions(state, d["high_actions"], d["low_actions"])

                # Manager (high-level) loss
                h_adv = (d["h_advantages"] - d["h_advantages"].mean()) / (d["h_advantages"].std() + 1e-8)
                h_ratio = torch.exp(ev["high_log_prob"] - d["h_log_probs_old"])
                h_surr  = torch.min(
                    h_ratio * h_adv,
                    h_ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * h_adv
                ).mean()
                h_vf    = 0.5 * (ev["high_value"] - d["h_returns"]).pow(2).mean()
                h_loss  = -h_surr + self.val_coef * h_vf - self.ent_coef * ev["high_entropy"].mean()

                self.manager_opt.zero_grad()
                h_loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.manager_opt.step()

                # Worker (low-level) loss
                l_adv = (d["l_advantages"] - d["l_advantages"].mean()) / (d["l_advantages"].std() + 1e-8)
                # Re-encode (detach state to avoid double-backward)
                state2 = self.model.encode_state(
                    d["contexts"], d["node_features"],
                    d["edge_index"], d["edge_attr"], d["n_edges"],
                ).detach()
                ev2    = self.model.evaluate_actions(state2, d["high_actions"], d["low_actions"])
                l_ratio = torch.exp(ev2["low_log_prob"] - d["l_log_probs_old"])
                l_surr  = torch.min(
                    l_ratio * l_adv,
                    l_ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * l_adv
                ).mean()
                l_vf    = 0.5 * (ev2["low_value"] - d["l_returns"]).pow(2).mean()
                l_loss  = -l_surr + self.val_coef * l_vf - self.ent_coef * ev2["low_entropy"].mean()

                self.worker_opt.zero_grad()
                l_loss.backward()
                nn.utils.clip_grad_norm_(self.model.worker.parameters(), self.max_grad_norm)
                self.worker_opt.step()

                metrics["h_policy_loss"] += float(h_surr)
                metrics["l_policy_loss"] += float(l_surr)
                metrics["h_value_loss"]  += float(h_vf)
                metrics["l_value_loss"]  += float(l_vf)
                metrics["h_entropy"]     += float(ev["high_entropy"].mean())
                metrics["l_entropy"]     += float(ev["low_entropy"].mean())
                count += 1

        self.buffer.clear()
        if count > 0:
            metrics = {k: v / count for k, v in metrics.items()}
        return metrics
