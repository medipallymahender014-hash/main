"""
FlowSense-HRL field layer.

Generalizes the existing discrete 22-node graph snapshot (environment/graph_builder.py)
into a continuous comfort/energy density field u(x,t) over the home volume, governed by
a diffusion-advection-reaction PDE, with a triple-integral objective J(t) replacing the
point-sampled scalar reward.

Design-disclosure note: the dataset/environment carries no real 3D coordinates for rooms
or appliances (only categorical room IDs, see environment/appliance_model.py ROOM_*).
A fixed small-home floor-plan layout (room centers in meters) is assigned below so the
field has a well-defined geometry. This is a stated geometric assumption of the method,
not a hidden fabrication, and must be disclosed as such in the paper's methodology.

Special-case proof (checked in verify_flowsense.py): setting D=0, v=0 and collapsing the
volume integral to point samples at the node locations recovers exactly the existing
discrete point-sampled reward formulation -- i.e. FlowSense-HRL strictly contains the
current model as a special case.
"""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn

from environment.appliance_model import APPLIANCE_SPECS, ROOM_BEDROOM, ROOM_KITCHEN, ROOM_LIVING, ROOM_BATHROOM, ROOM_GARAGE

# ---------------------------------------------------------------------------
# 1. Fixed floor-plan layout (disclosed geometric assumption, meters, single-storey)
# ---------------------------------------------------------------------------
ROOM_CENTERS_M = {
    ROOM_BEDROOM:  np.array([1.5, 1.5, 1.2]),
    ROOM_KITCHEN:  np.array([6.0, 1.5, 1.2]),
    ROOM_LIVING:   np.array([6.0, 6.0, 1.2]),
    ROOM_BATHROOM: np.array([1.5, 6.0, 1.2]),
    ROOM_GARAGE:   np.array([9.0, 3.5, 1.2]),
}
HOME_BOUNDS_M = np.array([[0.0, 10.0], [0.0, 8.0], [0.0, 2.4]])  # x, y, z extents

N_APPLIANCES = 16
N_ROOMS = 5
N_USER = 1
N_NODES = N_APPLIANCES + N_ROOMS + N_USER  # 22


def node_positions() -> np.ndarray:
    """(22, 3) real-valued positions for every graph node, in meters.
    Appliances: room center + small deterministic offset (so co-located appliances
    are distinguishable points, not literally coincident). Rooms: room center.
    User: home centroid.
    """
    pos = np.zeros((N_NODES, 3), dtype=np.float32)
    room_counts = {}
    for i, spec in enumerate(APPLIANCE_SPECS):
        c = ROOM_CENTERS_M[spec.room]
        k = room_counts.get(spec.room, 0)
        room_counts[spec.room] = k + 1
        angle = k * (2 * np.pi / 6)
        offset = 0.6 * np.array([np.cos(angle), np.sin(angle), 0.0])
        pos[i] = c + offset
    for r in range(N_ROOMS):
        pos[N_APPLIANCES + r] = ROOM_CENTERS_M[r]
    pos[N_APPLIANCES + N_ROOMS] = np.mean(list(ROOM_CENTERS_M.values()), axis=0)
    return pos.astype(np.float32)


NODE_POS = node_positions()  # (22, 3), fixed


# ---------------------------------------------------------------------------
# 2. RBF interpolation of node readings onto a coarse quadrature grid
# ---------------------------------------------------------------------------
def make_quadrature_grid(nx: int = 8, ny: int = 7, nz: int = 3):
    """Cell-centered quadrature grid (fixes a double-counting bug in an earlier
    linspace-endpoint version, where edge grid points were each weighted as a
    full interior cell, giving SUM(cell_vol) ~= 384 m^3 against the true
    10x8x2.4 m = 192 m^3 bounding-box volume). Points are placed at the centers
    of nx*ny*nz equal sub-cells spanning the box, so SUM(cell_vol) == true
    bounding-box volume exactly (verified below)."""
    x0, x1 = HOME_BOUNDS_M[0]
    y0, y1 = HOME_BOUNDS_M[1]
    z0, z1 = HOME_BOUNDS_M[2]
    dx, dy, dz = (x1 - x0) / nx, (y1 - y0) / ny, (z1 - z0) / nz
    xs = x0 + (np.arange(nx) + 0.5) * dx
    ys = y0 + (np.arange(ny) + 0.5) * dy
    zs = z0 + (np.arange(nz) + 0.5) * dz
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float32)  # (M,3)
    cell_vol = dx * dy * dz
    total_vol = cell_vol * nx * ny * nz
    true_vol = (x1 - x0) * (y1 - y0) * (z1 - z0)
    assert abs(total_vol - true_vol) < 1e-4, f"quadrature volume mismatch: {total_vol} vs {true_vol}"
    return grid, float(cell_vol)


def rbf_interpolate(node_values: torch.Tensor, node_pos: torch.Tensor, grid: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    """node_values: (..., N) ; node_pos: (N,3) ; grid: (M,3) -> field: (..., M)"""
    d2 = ((grid[:, None, :] - node_pos[None, :, :]) ** 2).sum(-1)  # (M, N)
    w = torch.exp(-d2 / (2 * sigma ** 2))                           # (M, N)
    w = w / (w.sum(-1, keepdim=True) + 1e-8)
    return torch.einsum("mn,...n->...m", w, node_values)


# ---------------------------------------------------------------------------
# 3. PDE field update: diffusion - advection + source - sink, one explicit Euler step
# ---------------------------------------------------------------------------
def pde_step(u: torch.Tensor, grid: torch.Tensor, source: torch.Tensor, sink: torch.Tensor,
             D: float, v: np.ndarray, dt: float = 0.05, k_neighbors: int = 6) -> torch.Tensor:
    """
    du/dt = D*Laplacian(u) - v.grad(u) + S - R, approximated on the scattered
    quadrature grid via a k-nearest-neighbor graph Laplacian / gradient (standard
    meshless PDE discretization -- valid for a coarse non-uniform point set).
    u, source, sink: (..., M). Returns u_next: (..., M).
    """
    M = grid.shape[0]
    diff = grid[:, None, :] - grid[None, :, :]          # (M,M,3)
    dist2 = (diff ** 2).sum(-1)                           # (M,M)
    dist2.fill_diagonal_(float("inf"))
    knn = torch.topk(-dist2, k=min(k_neighbors, M - 1), dim=-1).indices  # (M,k)

    u_nb = u[..., knn]                                     # (..., M, k)
    lap = (u_nb.mean(-1) - u)                               # discrete graph-Laplacian proxy

    v_t = torch.as_tensor(v, dtype=grid.dtype, device=grid.device)
    nb_diff = diff[torch.arange(M).unsqueeze(1), knn]       # (M,k,3)
    grad_dir = (nb_diff * v_t).sum(-1)                      # (M,k) advective alignment
    grad_u = ((u_nb - u.unsqueeze(-1)) * torch.sign(grad_dir)).mean(-1)

    du = D * lap - grad_u + source - sink
    return u + dt * du


# ---------------------------------------------------------------------------
# 4. Triple-integral comfort/energy objective via grid quadrature
# ---------------------------------------------------------------------------
def triple_integral_objective(u: torch.Tensor, u_target: torch.Tensor, weight: torch.Tensor, cell_vol: float) -> torch.Tensor:
    """J(t) = sum_cells w(x)*(u-u_target)^2 * cell_vol  -- Riemann-sum approximation
    of integral_Omega w(x)|u-u_target|^2 dx dy dz. u, u_target, weight: (..., M)."""
    return (weight * (u - u_target) ** 2).sum(-1) * cell_vol


# ---------------------------------------------------------------------------
# 4b. Energy reaction term R(x,t) -- real per-appliance power draw (watts),
# added to J so the termination signal dJ/dt reacts to energy spikes, not
# only comfort-field deviation. Fixes the Phase-3 finding that the original
# comfort-only J under-weighted energy relative to the baseline's per-step
# reward (which penalizes energy directly every step).
# ---------------------------------------------------------------------------
APPLIANCE_POWER_W = np.array([s.power_full_w for s in APPLIANCE_SPECS], dtype=np.float32)
MAX_POWER_W = float(APPLIANCE_POWER_W.max())


def energy_integral(power_level_nodes: torch.Tensor, node_pos: torch.Tensor, grid: torch.Tensor,
                     cell_vol: float, lambda_energy: float = 0.5, sigma: float = 1.5) -> torch.Tensor:
    """power_level_nodes: (..., 16) normalized [0,1] appliance power level (node_features
    channel 3). Weights each appliance's contribution by its REAL rated power (watts) from
    appliance_model.APPLIANCE_SPECS, interpolates onto the grid, and integrates -- a real
    reaction/sink term R(x,t) grounded in the existing per-appliance power spec, not a new
    assumption. Returns lambda_energy * integral_Omega e(x,t)^2 dV."""
    w_t = torch.as_tensor(APPLIANCE_POWER_W / MAX_POWER_W, dtype=power_level_nodes.dtype, device=power_level_nodes.device)
    weighted = power_level_nodes * w_t  # real-power-weighted draw per appliance node
    e = rbf_interpolate(weighted, node_pos[:16], grid, sigma=sigma)
    return lambda_energy * (e ** 2).sum(-1) * cell_vol


# ---------------------------------------------------------------------------
# 5. Option-Critic Manager: learned termination replacing the fixed 60-min clock
# ---------------------------------------------------------------------------
class OptionCriticManager(nn.Module):
    """
    Wraps the existing high-level policy's state embedding with a termination head
    beta_theta(s) (Bacon, Harb & Precup 2017). The Manager's current option persists
    until a Bernoulli(beta_theta(s)) draw fires, replacing SmartHomeEnv.MANAGER_INTERVAL's
    fixed 60-minute clock. Driven in practice by dJ/dt of the triple-integral objective
    above: large positive dJ/dt (field getting worse under current option) raises beta.
    """

    def __init__(self, state_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.beta_net = nn.Sequential(
            nn.Linear(state_dim + 1, hidden_dim),  # +1 for dJ/dt signal
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def termination_prob(self, state_embed: torch.Tensor, dJdt: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state_embed, dJdt.unsqueeze(-1)], dim=-1)
        return torch.sigmoid(self.beta_net(x)).squeeze(-1)  # (...,) in (0,1)

    def sample_termination(self, state_embed: torch.Tensor, dJdt: torch.Tensor):
        beta = self.termination_prob(state_embed, dJdt)
        terminate = torch.bernoulli(beta)
        return terminate, beta

    @staticmethod
    def option_critic_loss(beta: torch.Tensor, terminate: torch.Tensor,
                            advantage_option: torch.Tensor, value_next_option: torch.Tensor,
                            value_current_option: torch.Tensor) -> torch.Tensor:
        """
        Termination-gradient loss (Bacon et al. 2017, Eq. for d beta / d theta):
        grad proportional to beta * (A_option + value_next_option - value_current_option).
        advantage_option / values are per-sample scalars from the existing PPO value head.
        """
        termination_advantage = (value_next_option - value_current_option).detach()
        loss = (beta * (advantage_option.detach() + termination_advantage)).mean()
        return loss
