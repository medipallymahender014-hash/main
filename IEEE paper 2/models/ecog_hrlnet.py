"""
ECOG-HRLNet: Full integrated model.
Combines ContextualInputModule + GraphAttentionModule + HighLevelPolicy + LowLevelPolicy.
Total parameters: ~1.51M
"""
from __future__ import annotations
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn

from models.contextual_input  import ContextualInputModule
from models.graph_attention   import GraphAttentionModule
from models.high_level_policy import HighLevelPolicy
from models.low_level_policy  import LowLevelPolicy


class ECOGHRLNet(nn.Module):
    def __init__(self, cfg: dict, ablation: str = "full"):
        """
        ablation: 'full' | 'no_graph' | 'no_hierarchy' | 'no_context' | 'no_privacy'
        """
        super().__init__()
        mc = cfg["model"]
        self.ablation = ablation

        ctx_out  = mc["context_output_dim"]   # 128 or 256
        gat_out  = mc["gat_output_dim"]       # 64 or 128
        aemb_dim = mc["action_embed_dim"]     # 32 or 64

        # ── Module 1: Context encoder ─────────────────────────────────────
        if ablation == "no_context":
            # Replace GRU with a simple linear mean-pool
            self.context_encoder = nn.Sequential(
                nn.Flatten(start_dim=1),
                nn.Linear(mc["context_input_dim"] * 60, ctx_out),
                nn.ReLU(),
            )
            self._ctx_is_mlp = True
        else:
            self.context_encoder = ContextualInputModule(
                input_dim  = mc["context_input_dim"],
                hidden_dim = mc["context_hidden_dim"],
                output_dim = ctx_out,
            )
            self._ctx_is_mlp = False

        # ── Module 2: Graph attention ─────────────────────────────────────
        if ablation == "no_graph":
            # Replace GAT with MLP on mean-pooled node features
            self.graph_attention = nn.Sequential(
                nn.Linear(mc["gat_node_dim"], gat_out),
                nn.ReLU(),
            )
            self._gat_is_mlp = True
        else:
            self.graph_attention = GraphAttentionModule(
                node_dim   = mc["gat_node_dim"],
                hidden_dim = mc["gat_hidden_dim"],
                output_dim = gat_out,
                heads      = mc["gat_heads"],
                dropout    = mc["gat_dropout"],
            )
            self._gat_is_mlp = False

        combined_dim = ctx_out + gat_out   # 192 or 384
        self.combined_dim = combined_dim

        # ── Module 3: High-level policy (Manager) ─────────────────────────
        self.manager = HighLevelPolicy(
            input_dim        = combined_dim,
            hidden_dims      = mc["manager_hidden"],
            n_actions        = mc["n_high_actions"],
            action_embed_dim = aemb_dim,
        )

        # ── Module 4: Low-level policy (Worker) ───────────────────────────
        worker_input_dim = combined_dim + aemb_dim
        self.worker = LowLevelPolicy(
            input_dim    = worker_input_dim,
            hidden_dims  = mc["worker_hidden"],
            n_appliances = 16,
            n_actions    = mc["n_low_actions"],
        )

        self._print_param_count()

    # ------------------------------------------------------------------
    def encode_state(
        self,
        context:       torch.Tensor,
        node_features: torch.Tensor,
        edge_index:    torch.Tensor,
        edge_attr:     torch.Tensor,
        n_edges:       Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = context.size(0)

        # Context embedding
        if self._ctx_is_mlp:
            ctx_emb = self.context_encoder(context)   # (B, ctx_out)
        else:
            ctx_emb = self.context_encoder(context)   # (B, ctx_out)

        # Graph embedding
        if self._gat_is_mlp:
            # Mean-pool node features, then MLP
            if node_features.dim() == 3:
                nf_mean = node_features.mean(dim=1)   # (B, node_dim)
            else:
                nf_mean = node_features.mean(dim=0, keepdim=True).expand(B, -1)
            graph_emb = self.graph_attention(nf_mean)  # (B, gat_out)
        else:
            if node_features.dim() == 3:
                N = node_features.size(1)
                x_flat = node_features.reshape(B * N, -1)
                batch  = torch.arange(B, device=context.device).repeat_interleave(N)
                ei = edge_index.clone()
                if n_edges is not None:
                    ne = int(n_edges[0].item()) if n_edges.dim() > 0 else int(n_edges.item())
                    ei = ei[:, :ne]
                ei_batched = self._batch_edge_index(ei, N, B, context.device)
                graph_emb  = self.graph_attention(x_flat, ei_batched, edge_attr, batch)
            else:
                graph_emb = self.graph_attention(node_features, edge_index, edge_attr)
                graph_emb = graph_emb.expand(B, -1)

        return torch.cat([ctx_emb, graph_emb], dim=-1)

    def select_action(
        self,
        context:       torch.Tensor,
        node_features: torch.Tensor,
        edge_index:    torch.Tensor,
        edge_attr:     torch.Tensor,
        n_edges:       Optional[torch.Tensor] = None,
        high_action:   Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Dict:
        state = self.encode_state(context, node_features, edge_index, edge_attr, n_edges)

        if high_action is None:
            h_act, h_lp, h_val = self.manager.select_action(state, deterministic)
        else:
            h_act = high_action
            _, h_lp, h_val = self.manager.evaluate_actions(state, h_act)

        h_emb    = self.manager.embed_action(h_act)
        w_input  = torch.cat([state, h_emb], dim=-1)
        l_act, l_lp, l_val = self.worker.select_action(w_input, deterministic)

        return {
            "high_action":   h_act,
            "low_actions":   l_act,
            "high_log_prob": h_lp,
            "low_log_prob":  l_lp,
            "high_value":    h_val,
            "low_value":     l_val,
            "state":         state,
        }

    def evaluate_actions(
        self,
        state:        torch.Tensor,
        high_actions: torch.Tensor,
        low_actions:  torch.Tensor,
    ) -> Dict:
        h_lp, h_ent, h_val = self.manager.evaluate_actions(state, high_actions)
        h_emb   = self.manager.embed_action(high_actions)
        w_input = torch.cat([state, h_emb], dim=-1)
        l_lp, l_ent, l_val = self.worker.evaluate_actions(w_input, low_actions)
        return {
            "high_log_prob": h_lp,  "high_entropy": h_ent, "high_value": h_val,
            "low_log_prob":  l_lp,  "low_entropy":  l_ent, "low_value":  l_val,
        }

    @staticmethod
    def _batch_edge_index(edge_index: torch.Tensor, N: int, B: int,
                          device: torch.device) -> torch.Tensor:
        offsets = torch.arange(B, device=device).unsqueeze(-1) * N  # (B, 1)
        repeated = edge_index.unsqueeze(0).expand(B, -1, -1)        # (B, 2, E)
        batched  = repeated + offsets.unsqueeze(1)                   # (B, 2, E)
        return batched.reshape(2, -1)                                # (2, B*E)

    def _print_param_count(self) -> None:
        total = sum(p.numel() for p in self.parameters()) / 1e6
        ctx   = sum(p.numel() for p in self.context_encoder.parameters()) / 1e6
        gat   = sum(p.numel() for p in self.graph_attention.parameters()) / 1e6
        mgr   = sum(p.numel() for p in self.manager.parameters()) / 1e6
        wkr   = sum(p.numel() for p in self.worker.parameters()) / 1e6
        print(f"ECOG-HRLNet parameters:")
        print(f"  Context encoder : {ctx:.2f}M")
        print(f"  Graph attention : {gat:.2f}M")
        print(f"  Manager (HLP)   : {mgr:.2f}M")
        print(f"  Worker  (LLP)   : {wkr:.2f}M")
        print(f"  Total           : {total:.2f}M")

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str, device: torch.device) -> None:
        self.load_state_dict(torch.load(path, map_location=device))
