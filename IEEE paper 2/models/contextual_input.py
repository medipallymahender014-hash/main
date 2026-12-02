"""
Contextual Input Module — GRU-based temporal encoder.
Input:  (B, T, F) with T=history_window, F=context_dim
Output: (B, output_dim=128) contextual embedding
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextualInputModule(nn.Module):
    def __init__(
        self,
        input_dim:  int = 11,
        hidden_dim: int = 128,
        output_dim: int = 128,
        n_layers:   int = 2,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.norm     = nn.LayerNorm(input_dim)
        self.proj     = nn.Linear(input_dim, 64)
        self.gru      = nn.GRU(64, hidden_dim, num_layers=n_layers,
                               batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.out_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, F)
        returns: (B, output_dim)
        """
        x = self.norm(x)
        x = F.elu(self.proj(x))          # (B, T, 64)
        _, h = self.gru(x)               # h: (n_layers, B, hidden_dim)
        h_last = self.dropout(h[-1])     # (B, hidden_dim)
        return self.out_proj(h_last)     # (B, output_dim)
