"""
Phase 2: FlowSense-HRL training loop.

Same base model/env/PPO infrastructure as training/train_phase1.py; the only
change is replacing the fixed MANAGER_INTERVAL (60-min) clock with the learned
OptionCriticManager termination, driven by dJ/dt of the triple-integral comfort
objective computed over the RBF-interpolated field (models/flowsense_field.py).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from utils.seed import set_seed, get_device
from utils.logger import ECOGLogger
from environment.smart_home_env import SmartHomeEnv
from models.ecog_hrlnet import ECOGHRLNet
from training.ppo_trainer import PPOTrainer, Transition
from models.flowsense_field import (
    NODE_POS, make_quadrature_grid, rbf_interpolate, triple_integral_objective,
    energy_integral, OptionCriticManager,
)


def _obs_to_tensors(obs: dict, device: torch.device):
    def _t(x, dtype=torch.float32):
        return torch.tensor(x, dtype=dtype, device=device).unsqueeze(0)
    return (
        _t(obs["context"]),
        _t(obs["node_features"]),
        torch.tensor(obs["edge_index"], dtype=torch.long, device=device),
        _t(obs["edge_attr"]),
        torch.tensor(obs["n_edges"], dtype=torch.long, device=device),
    )


def run_episode_flowsense(env, model, mgr, trainer, device, grid_ctx, warmup=False, deterministic=False):
    node_pos, grid, cell_vol = grid_ctx
    obs, _ = env.reset()
    done = False
    total_reward = total_energy = total_comfort_v = 0.0
    step = 0
    ep_h_action = 0
    J_prev = None
    J_ema = None  # EMA-smoothed J for a less noisy dJ/dt (fixes v2's 1-step termination collapse)
    EMA_ALPHA = 0.2
    option_durations = []
    cur_duration = 0
    terminations = 0
    h_val_prev = None
    step_betas, step_rewards, step_h_vals = [], [], []

    while not done:
        ctx, nf, ei, ea, ne = _obs_to_tensors(obs, device)

        with torch.no_grad():
            if warmup:
                action_dict = env.action_space.sample()
                h_act = torch.LongTensor([action_dict["high_level"]]).to(device)
                l_act = torch.LongTensor(action_dict["low_level"]).unsqueeze(0).to(device)
                h_lp = l_lp = h_val = l_val = torch.zeros(1, device=device)
                state = torch.zeros(1, 384, device=device)
            else:
                result = model.select_action(ctx, nf, ei, ea, ne, deterministic=deterministic)
                h_act, l_act = result["high_action"], result["low_actions"]
                h_lp, l_lp = result["high_log_prob"], result["low_log_prob"]
                h_val, l_val = result["high_value"], result["low_value"]
                state = result["state"]

            # --- FlowSense field + triple-integral objective (comfort + energy) ---
            node_vals = nf[0, :, 0] if nf.dim() == 3 else nf[:, 0]  # first channel as field signal
            power_level = nf[0, :16, 3] if nf.dim() == 3 else nf[:16, 3]  # real appliance power-level channel
            u = rbf_interpolate(node_vals.unsqueeze(0), node_pos, grid, sigma=1.5)
            u_target = torch.zeros_like(u)
            weight = torch.ones_like(u)
            J_comfort = triple_integral_objective(u, u_target, weight, cell_vol)
            # lambda_energy lowered 0.5->0.05: v2's full-weight energy term made every
            # appliance on/off blip fire a termination (mean duration collapsed to 1.13
            # steps), destroying the point of hierarchical persistence. Energy still
            # contributes to the field objective, now subordinate to comfort as the
            # primary driver of *when* to re-decide.
            J_energy = energy_integral(power_level.unsqueeze(0), node_pos, grid, cell_vol, lambda_energy=0.05)
            J = J_comfort + J_energy
            # EMA-smoothed J (not raw instantaneous difference): dJ/dt now reflects the
            # sustained trend, not single-step sensor noise -- directly fixes the
            # diagnosed "noisy, trigger-happy termination" root cause from v2.
            J_ema = J.clone() if J_ema is None else EMA_ALPHA * J + (1 - EMA_ALPHA) * J_ema
            dJdt = torch.zeros(1, device=device) if J_prev is None else (J_ema - J_prev) / 0.05
            J_prev = J_ema

        # Termination network kept outside no_grad -- its forward pass must stay
        # in the autograd graph so the termination-gradient loss can backprop
        # through beta into mgr's parameters (actions themselves are still
        # selected without grad, matching standard PPO practice).
        if step == 0:
            terminate_flag = torch.ones(1, device=device)
            beta = torch.ones(1, device=device)
        elif not warmup:
            terminate_flag, beta = mgr.sample_termination(state, dJdt)
        else:
            with torch.no_grad():
                terminate_flag, beta = mgr.sample_termination(state, dJdt)
        if not warmup:
            step_betas.append(beta)
            step_h_vals.append(h_val.clone())

        if bool(terminate_flag.item()) or step == 0:
            ep_h_action = int(h_act[0].item())
            if step > 0:
                terminations += 1
                option_durations.append(cur_duration)
            cur_duration = 0
        cur_duration += 1

        gym_action = {"high_level": ep_h_action, "low_level": l_act[0].cpu().numpy()}
        next_obs, reward, terminated, truncated, info = env.step(gym_action)
        done = terminated or truncated

        if not warmup and trainer is not None:
            trainer.buffer.push(Transition(
                context=obs["context"], node_features=obs["node_features"],
                edge_index=obs["edge_index"][:, :int(obs["n_edges"][0])],
                edge_attr=obs["edge_attr"][:int(obs["n_edges"][0])],
                n_edges=int(obs["n_edges"][0]),
                high_action=ep_h_action, low_actions=gym_action["low_level"],
                high_log_prob=float(h_lp[0].item()), low_log_prob=float(l_lp[0].item()),
                high_value=float(h_val[0].item()), low_value=float(l_val[0].item()),
                reward=reward, done=done,
            ))

        obs = next_obs
        total_reward += reward
        total_energy += info["energy_kwh"]
        total_comfort_v += info["comfort_viol"]
        if not warmup:
            step_rewards.append(reward)
        step += 1
        h_val_prev = h_val

    if cur_duration > 0:
        option_durations.append(cur_duration)

    mgr_loss_val = None
    if not warmup and len(step_betas) > 1:
        # Simplified termination-gradient update (Bacon et al. 2017): per-step
        # discounted return-to-go as the option return, existing Manager value
        # head (h_val) as the baseline -- disclosed simplification, not a
        # separate learned option-value Q(s,o); this is what the current
        # infrastructure provides without adding a second value network.
        gamma = 0.95
        G = 0.0
        returns = []
        for r in reversed(step_rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns_t = torch.tensor(returns[:len(step_betas)], dtype=torch.float32, device=device)
        baselines_t = torch.cat(step_h_vals).detach()
        betas_t = torch.cat(step_betas)
        advantage_option = returns_t - baselines_t
        value_next_option = baselines_t.roll(-1, 0)
        value_next_option[-1] = baselines_t[-1]
        mgr_loss = OptionCriticManager.option_critic_loss(
            betas_t, torch.ones_like(betas_t), advantage_option, value_next_option, baselines_t,
        )
        mgr_loss_val = float(mgr_loss.item())

    return {
        "reward": total_reward, "energy_kwh": total_energy, "comfort_viol": total_comfort_v,
        "n_terminations": terminations,
        "mean_option_duration": float(np.mean(option_durations)) if option_durations else float(step),
        "_mgr_loss_tensor": mgr_loss if not warmup and len(step_betas) > 1 else None,
        "mgr_loss": mgr_loss_val,
    }


def train(cfg: dict, seed: int, episodes: int, log_tag: str = "flowsense"):
    set_seed(seed)
    device = get_device(cfg["training"]["device"])

    logger = ECOGLogger(log_dir=cfg["logging"]["log_dir"], run_name=f"{log_tag}_seed{seed}",
                         use_tensorboard=False)
    ckpt_dir = Path(cfg["logging"]["checkpoint_dir"]) / "flowsense"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = SmartHomeEnv(cfg, rng_seed=seed)
    model = ECOGHRLNet(cfg).to(device)
    trainer = PPOTrainer(model, cfg, device)
    mgr = OptionCriticManager(state_dim=cfg["model"]["context_output_dim"] + cfg["model"]["gat_output_dim"]).to(device)
    mgr_opt = torch.optim.Adam(mgr.parameters(), lr=1e-4)

    node_pos_t = torch.tensor(NODE_POS, device=device)
    grid, cell_vol = make_quadrature_grid()
    grid_t = torch.tensor(grid, device=device)
    grid_ctx = (node_pos_t, grid_t, cell_vol)

    warmup_episodes = cfg["training"]["warmup_episodes"]
    episode_log = []

    for ep in range(episodes):
        warmup = ep < warmup_episodes
        res = run_episode_flowsense(env, model, mgr, trainer, device, grid_ctx, warmup=warmup)

        loss_metrics = {}
        if not warmup and len(trainer.buffer) >= min(cfg["training"]["batch_size"], 64):
            loss_metrics = trainer.update()

        mgr_loss_tensor = res.pop("_mgr_loss_tensor", None)
        if mgr_loss_tensor is not None:
            mgr_opt.zero_grad()
            mgr_loss_tensor.backward()
            mgr_opt.step()

        episode_log.append(res)
        log_row = {k: v for k, v in res.items() if v is not None}
        logger.log_episode(ep, {**log_row, **{k: round(v, 5) for k, v in loss_metrics.items()}})

    model.save(str(ckpt_dir / f"flowsense_seed{seed}_final.pt"))
    logger.close()
    return model, episode_log


if __name__ == "__main__":
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config_sci.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model, log = train(cfg, args.seed, args.episodes)
    rewards = [r["reward"] for r in log]
    print(f"Seed {args.seed}: {len(log)} episodes, mean reward {np.mean(rewards):.3f}, "
          f"mean option duration {np.mean([r['mean_option_duration'] for r in log]):.2f} steps")
