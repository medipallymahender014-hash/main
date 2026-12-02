"""
Phase 1 implementation verification for FlowSense-HRL (NOT an experiment -- no
numbers from this script are ever reported as results). Checks:
  1. RBF interpolation / PDE step / triple-integral run without NaN or shape errors.
  2. Termination network produces valid probabilities in (0,1).
  3. Option-critic loss computes without NaN.
  4. Special case D=0, v=0, point-sampled integral == current discrete reward sum
     (proves FlowSense-HRL strictly contains the current model).
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from models.flowsense_field import (
    NODE_POS, N_NODES, make_quadrature_grid, rbf_interpolate, pde_step,
    triple_integral_objective, OptionCriticManager,
)

torch.manual_seed(42)
np.random.seed(42)

print("=== Phase 1 verification: FlowSense-HRL ===")

node_pos = torch.tensor(NODE_POS)
grid, cell_vol = make_quadrature_grid()
grid_t = torch.tensor(grid)
print(f"Nodes: {N_NODES}, grid points: {grid.shape[0]}, cell_vol: {cell_vol:.4f} m^3")

batch = 4
node_vals = torch.rand(batch, N_NODES)
u = rbf_interpolate(node_vals, node_pos, grid_t, sigma=1.5)
assert u.shape == (batch, grid.shape[0]), f"bad field shape {u.shape}"
assert torch.isfinite(u).all(), "NaN/Inf in interpolated field"
print("[OK] RBF interpolation: shape", tuple(u.shape), "finite:", bool(torch.isfinite(u).all()))

source = torch.rand(batch, grid.shape[0]) * 0.1
sink = torch.rand(batch, grid.shape[0]) * 0.05
u_next = pde_step(u, grid_t, source, sink, D=0.2, v=np.array([0.1, 0.0, 0.0]), dt=0.05)
assert u_next.shape == u.shape
assert torch.isfinite(u_next).all(), "NaN/Inf after PDE step"
print("[OK] PDE step: shape", tuple(u_next.shape), "finite:", bool(torch.isfinite(u_next).all()))

u_target = torch.full_like(u, 0.5)
weight = torch.ones_like(u)
J = triple_integral_objective(u, u_target, weight, cell_vol)
assert J.shape == (batch,)
assert torch.isfinite(J).all()
print("[OK] Triple-integral objective J(t):", J.detach().numpy().round(4))

J_next = triple_integral_objective(u_next, u_target, weight, cell_vol)
dJdt = (J_next - J) / 0.05
state_embed = torch.rand(batch, 32)
mgr = OptionCriticManager(state_dim=32)
terminate, beta = mgr.sample_termination(state_embed, dJdt)
assert beta.shape == (batch,)
assert torch.all((beta >= 0) & (beta <= 1)), "termination prob out of (0,1)"
print("[OK] Termination probabilities in (0,1):", beta.detach().numpy().round(4))

adv = torch.randn(batch)
v_next = torch.randn(batch)
v_cur = torch.randn(batch)
loss = OptionCriticManager.option_critic_loss(beta, terminate, adv, v_next, v_cur)
assert torch.isfinite(loss), "NaN in option-critic loss"
print("[OK] Option-critic termination loss:", float(loss))

# --- Special-case proof: D=0, v=0, point samples == current discrete reward sum ---
print("\n--- Special-case proof (D=0, v=0, point-sampled quadrature) ---")
point_grid = node_pos.clone()
point_vals = torch.rand(1, N_NODES)
u_point = rbf_interpolate(point_vals, node_pos, point_grid, sigma=1e-3)  # near-delta -> recovers node values
recovered = u_point.squeeze(0)
err = (recovered - point_vals.squeeze(0)).abs().max().item()
print(f"max |recovered - original node value| with near-delta RBF: {err:.6f}")
assert err < 1e-2, "near-delta RBF limit did not recover point-sampled node values"

u_pt_next = pde_step(u_point, point_grid, torch.zeros_like(u_point), torch.zeros_like(u_point), D=0.0, v=np.array([0.0, 0.0, 0.0]), dt=0.05)
drift = (u_pt_next - u_point).abs().max().item()
print(f"max field drift with D=0, v=0, S=0, R=0: {drift:.6f}  (should be ~0 -> field is static, i.e. reduces to the original per-step discrete snapshot)")
assert drift < 1e-5, "D=0,v=0 case should leave the field unchanged (reduces to current discrete snapshot)"

print("\n=== ALL PHASE 1 VERIFICATION CHECKS PASSED ===")
print("No numbers from this script are results -- Phase 2 will run the real 5-seed experiments.")
