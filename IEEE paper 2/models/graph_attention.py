"""
Graph Intelligence Layer — Graph Attention Network (GAT).
Uses torch_geometric GATConv with a pure-PyTorch fallback.
Input:  node_features (N, node_dim), edge_index (2, E), edge_attr (E, edge_dim)
Output: graph_embedding (B, output_dim) via mean pooling
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv, global_mean_pool
    _TG_AVAILABLE = True
except ImportError:
    _TG_AVAILABLE = False


# ---------------------------------------------------------------------------
# Pure-PyTorch fallback GAT (used when torch_geometric is unavailable)
# ---------------------------------------------------------------------------
class _PureGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int, concat: bool, dropout: float):
        super().__init__()
        self.heads   = heads
        self.concat  = concat
        self.out_dim = out_dim
        self.W  = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.a  = nn.Parameter(torch.zeros(1, heads, 2 * out_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        Wh = self.W(x).view(N, self.heads, self.out_dim)   # (N, H, d)

        src, dst = edge_index[0], edge_index[1]
        Wh_src = Wh[src]   # (E, H, d)
        Wh_dst = Wh[dst]   # (E, H, d)
        e = (self.a * torch.cat([Wh_src, Wh_dst], dim=-1)).sum(-1)  # (E, H)
        e = F.leaky_relu(e, 0.2)

        # Softmax per destination node
        alpha = torch.zeros(N, N, self.heads, device=x.device)
        alpha[src, dst] = e
        alpha = F.softmax(alpha, dim=1)                    # (N, N, H)
        alpha = self.dropout(alpha)

        # Aggregate
        out = torch.einsum("ijh,jhd->ihd", alpha, Wh)     # (N, H, d)
        if self.concat:
            return F.elu(out.reshape(N, self.heads * self.out_dim))
        return F.elu(out.mean(dim=1))                      # (N, d)


class _PureGATModule(nn.Module):
    def __init__(self, node_dim, hidden_dim, output_dim, heads, dropout):
        super().__init__()
        self.layer1 = _PureGATLayer(node_dim, hidden_dim, heads, concat=True, dropout=dropout)
        self.layer2 = _PureGATLayer(hidden_dim * heads, output_dim, heads, concat=False, dropout=dropout)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch=None):
        x = self.layer1(x, edge_index)
        x = self.drop(x)
        x = self.layer2(x, edge_index)
        if batch is None:
            return x.mean(dim=0, keepdim=True)
        # Manual mean pooling over batch
        B = int(batch.max().item()) + 1
        out = torch.zeros(B, x.size(-1), device=x.device)
        count = torch.zeros(B, 1, device=x.device)
        out.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
        count.scatter_add_(0, batch.unsqueeze(-1), torch.ones(len(x), 1, device=x.device))
        return out / count.clamp(min=1)


# ---------------------------------------------------------------------------
# Public module (auto-selects backend)
# ---------------------------------------------------------------------------
class GraphAttentionModule(nn.Module):
    """
    GAT module: node_dim → hidden_dim (×heads concat) → output_dim (mean-pool heads).
    """
    def __init__(
        self,
        node_dim:   int = 32,
        hidden_dim: int = 64,
        output_dim: int = 64,
        heads:      int = 4,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.output_dim = output_dim
        self._use_tg    = _TG_AVAILABLE

        if _TG_AVAILABLE:
            self.conv1 = GATConv(node_dim,           hidden_dim, heads=heads,
                                 dropout=dropout, concat=True)
            self.conv2 = GATConv(hidden_dim * heads, output_dim, heads=heads,
                                 dropout=dropout, concat=False)
        else:
            self._gat = _PureGATModule(node_dim, hidden_dim, output_dim, heads, dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x:          torch.Tensor,   # (N, node_dim)  or (B*N, node_dim)
        edge_index: torch.Tensor,   # (2, E)
        edge_attr:  torch.Tensor = None,
        batch:      torch.Tensor = None,  # (N,) node-to-graph mapping
    ) -> torch.Tensor:
        """Returns (B, output_dim) graph-level embedding."""
        if self._use_tg:
            x = F.elu(self.conv1(x, edge_index))
            x = self.dropout(x)
            x = self.conv2(x, edge_index)
            if batch is None:
                batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            return global_mean_pool(x, batch)   # (B, output_dim)
        else:
            return self._gat(x, edge_index, batch)
