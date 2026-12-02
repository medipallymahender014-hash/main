"""
Real rerun for Review Problems 4 & 5 (reduced scale, honestly disclosed):
 - Fixed-clock baseline (MANAGER_INTERVAL=60min clock), 5 seeds
 - FlowSense-HRL v1 (comfort-only field termination), 5 seeds
 - Standard Option-Critic (learned termination from state embedding ONLY,
   dJ/dt forced to zero so the field signal cannot drive termination), 5 seeds

Episode count reduced from the original 300/seed to N_EPISODES/seed because a
full-scale 300-episode x 5-seed x 3-variant rerun is not practical within this
session's time budget (the original v1 run alone took ~21000s for 5 seeds).
This is a real, smaller-scale rerun, not a fabricated one -- disclosed as such
in the paper.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from utils.seed import set_seed, get_device
from environment.smart_home_env import SmartHomeEnv, MANAGER_INTERVAL
from models.ecog_hrlnet import ECOGHRLNet
from training.ppo_trainer import PPOTrainer, Transition
from models.flowsense_field import (
    NODE_POS, make_quadrature_grid, rbf_interpolate, triple_integral_objective,
    energy_integral, OptionCriticManager,
)

SEEDS = [42, 7, 123, 256, 999]
N_EPISODES = 30
WARMUP = 5
OUT = Path("phase3_results/problems_4_5_rerun_gridfix.json")


def _obs_to_tensors(obs, device):
    def _t(x, dtype=torch.float32):
        return torch.tensor(x, dtype=dtype, device=device).unsqueeze(0)
    return (
        _t(obs["context"]), _t(obs["node_features"]),
        torch.tensor(obs["edge_index"], dtype=torch.long, device=device),
        _t(obs["edge_attr"]),
        torch.tensor(obs["n_edges"], dtype=torch.long, device=device),
    )


def run_episode_fixed_clock(env, model, trainer, device, warmup):
    obs, _ = env.reset()
    done = False
    total_reward = total_energy = total_comfort = 0.0
    ep_h_action = 0
    step = 0
    while not done:
        ctx, nf, ei, ea, ne = _obs_to_tensors(obs, device)
        with torch.no_grad():
            if warmup:
                action_dict = env.action_space.sample()
                h_act = torch.LongTensor([action_dict["high_level"]]).to(device)
                l_act = torch.LongTensor(action_dict["low_level"]).unsqueeze(0).to(device)
                h_lp = l_lp = h_val = l_val = torch.zeros(1, device=device)
            else:
                result = model.select_action(ctx, nf, ei, ea, ne, deterministic=False)
                h_act, l_act = result["high_action"], result["low_actions"]
                h_lp, l_lp = result["high_log_prob"], result["low_log_prob"]
                h_val, l_val = result["high_value"], result["low_value"]
        if step % MANAGER_INTERVAL == 0:
            ep_h_action = int(h_act[0].item())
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
        total_comfort += info["comfort_viol"]
        step += 1
    return total_reward, total_energy, total_comfort


def run_episode_learned_termination(env, model, mgr, trainer, device, grid_ctx, warmup,
                                     use_field_signal: bool):
    """Shared loop for both FlowSense-HRL (use_field_signal=True, real dJ/dt) and the
    standard Option-Critic baseline (use_field_signal=False, dJ/dt forced to zero so
    the only input driving termination is the state embedding -- isolates the benefit
    of learned termination alone from the benefit of the field-driven signal)."""
    node_pos, grid, cell_vol = grid_ctx
    obs, _ = env.reset()
    done = False
    total_reward = total_energy = total_comfort = 0.0
    step = 0
    ep_h_action = 0
    J_prev = J_ema = None
    EMA_ALPHA = 0.2
    option_durations = []
    cur_duration = 0
    terminations = 0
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
                result = model.select_action(ctx, nf, ei, ea, ne, deterministic=False)
                h_act, l_act = result["high_action"], result["low_actions"]
                h_lp, l_lp = result["high_log_prob"], result["low_log_prob"]
                h_val, l_val = result["high_value"], result["low_value"]
                state = result["state"]

            if use_field_signal:
                node_vals = nf[0, :, 0] if nf.dim() == 3 else nf[:, 0]
                power_level = nf[0, :16, 3] if nf.dim() == 3 else nf[:16, 3]
                u = rbf_interpolate(node_vals.unsqueeze(0), node_pos, grid, sigma=1.5)
                u_target = torch.zeros_like(u)
                weight = torch.ones_like(u)
                J_comfort = triple_integral_objective(u, u_target, weight, cell_vol)
                J_energy = energy_integral(power_level.unsqueeze(0), node_pos, grid, cell_vol, lambda_energy=0.05)
                J = J_comfort + J_energy
                J_ema = J.clone() if J_ema is None else EMA_ALPHA * J + (1 - EMA_ALPHA) * J_ema
                dJdt = torch.zeros(1, device=device) if J_prev is None else (J_ema - J_prev) / 0.05
                J_prev = J_ema
            else:
                # Standard Option-Critic: no field signal at all -- dJ/dt forced to
                # zero every step, so beta_theta(s) can only use the state embedding.
                dJdt = torch.zeros(1, device=device)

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
        total_comfort += info["comfort_viol"]
        if not warmup:
            step_rewards.append(reward)
        step += 1

    if cur_duration > 0:
        option_durations.append(cur_duration)

    mgr_loss_tensor = None
    if not warmup and len(step_betas) > 1:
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
        mgr_loss_tensor = OptionCriticManager.option_critic_loss(
            betas_t, torch.ones_like(betas_t), advantage_option, value_next_option, baselines_t,
        )

    return {
        "reward": total_reward, "energy_kwh": total_energy, "comfort_viol": total_comfort,
        "n_terminations": terminations,
        "mean_option_duration": float(np.mean(option_durations)) if option_durations else float(step),
        "_mgr_loss_tensor": mgr_loss_tensor,
    }


def run_variant_fixed_clock(cfg, seed):
    set_seed(seed)
    device = get_device(cfg["training"]["device"])
    env = SmartHomeEnv(cfg, rng_seed=seed)
    model = ECOGHRLNet(cfg).to(device)
    trainer = PPOTrainer(model, cfg, device)
    rewards, energies, comforts = [], [], []
    for ep in range(N_EPISODES):
        warmup = ep < WARMUP
        r, e, c = run_episode_fixed_clock(env, model, trainer, device, warmup)
        if not warmup and len(trainer.buffer) >= min(cfg["training"]["batch_size"], 64):
            trainer.update()
        rewards.append(r); energies.append(e); comforts.append(c)
    return {"rewards": rewards, "energies": energies, "comforts": comforts}


def run_variant_learned(cfg, seed, use_field_signal):
    set_seed(seed)
    device = get_device(cfg["training"]["device"])
    env = SmartHomeEnv(cfg, rng_seed=seed)
    model = ECOGHRLNet(cfg).to(device)
    trainer = PPOTrainer(model, cfg, device)
    mgr = OptionCriticManager(state_dim=cfg["model"]["context_output_dim"] + cfg["model"]["gat_output_dim"]).to(device)
    mgr_opt = torch.optim.Adam(mgr.parameters(), lr=1e-4)
    node_pos_t = torch.tensor(NODE_POS, device=device)
    grid, cell_vol = make_quadrature_grid()
    grid_t = torch.tensor(grid, device=device)
    grid_ctx = (node_pos_t, grid_t, cell_vol)

    rewards, energies, comforts, durations, term_counts = [], [], [], [], []
    for ep in range(N_EPISODES):
        warmup = ep < WARMUP
        res = run_episode_learned_termination(env, model, mgr, trainer, device, grid_ctx,
                                               warmup, use_field_signal=use_field_signal)
        if not warmup and len(trainer.buffer) >= min(cfg["training"]["batch_size"], 64):
            trainer.update()
        mgr_loss_tensor = res.pop("_mgr_loss_tensor", None)
        if mgr_loss_tensor is not None:
            mgr_opt.zero_grad()
            mgr_loss_tensor.backward()
            mgr_opt.step()
        rewards.append(res["reward"]); energies.append(res["energy_kwh"]); comforts.append(res["comfort_viol"])
        durations.append(res["mean_option_duration"]); term_counts.append(res["n_terminations"])
    return {"rewards": rewards, "energies": energies, "comforts": comforts,
            "mean_option_durations": durations, "n_terminations": term_counts}


def summarize(rewards, last_n=10):
    arr = np.array(rewards[-last_n:])
    return {"mean": float(arr.mean()), "std": float(arr.std())}


def main():
    with open("config/config_sci.yaml") as f:
        cfg = yaml.safe_load(f)

    results = {"n_episodes": N_EPISODES, "warmup": WARMUP, "seeds": SEEDS, "variants": {}}
    t0 = time.time()

    for variant_name, fn in [
        ("fixed_clock_baseline", lambda s: run_variant_fixed_clock(cfg, s)),
        ("flowsense_v1_rerun", lambda s: run_variant_learned(cfg, s, True)),
        ("option_critic_standard", lambda s: run_variant_learned(cfg, s, False)),
    ]:
        print(f"=== variant: {variant_name} ===", flush=True)
        seed_results = {}
        for seed in SEEDS:
            t_seed = time.time()
            out = fn(seed)
            out["last10_summary"] = summarize(out["rewards"])
            seed_results[str(seed)] = out
            print(f"  seed {seed}: mean_last10={out['last10_summary']['mean']:.3f} "
                  f"({time.time()-t_seed:.1f}s)", flush=True)
            results["variants"].setdefault(variant_name, {})
            results["variants"][variant_name] = seed_results
            OUT.parent.mkdir(exist_ok=True)
            with open(OUT, "w") as f:
                json.dump(results, f, indent=1)
        results["variants"][variant_name] = seed_results

    results["elapsed_sec"] = time.time() - t0
    results["status"] = "complete"
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)
    print(f"DONE in {results['elapsed_sec']:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
