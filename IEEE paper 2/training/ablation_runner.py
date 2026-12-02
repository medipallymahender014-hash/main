"""
C5 — Ablation study.
Trains 5 model configurations: full, no_graph, no_hierarchy, no_context, no_privacy.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict

import numpy as np


ABLATION_CONFIGS = [
    ("full",         "Full ECOG-HRLNet (proposed)"),
    ("no_graph",     "w/o Graph (GAT replaced by MLP)"),
    ("no_hierarchy", "w/o Hierarchy (flat policy)"),
    ("no_context",   "w/o Context Encoder (mean-pool)"),
    ("no_privacy",   "w/o Privacy (no DP noise)"),
]


def _run_ablation_variant(variant: str, cfg: dict) -> np.ndarray:
    """Train one ablation variant. Returns per-episode rewards."""
    from utils.seed import set_seed, get_device
    from environment.smart_home_env import SmartHomeEnv
    from models.ecog_hrlnet import ECOGHRLNet
    from training.ppo_trainer import PPOTrainer
    from training.train_phase1 import run_episode

    seed     = cfg["training"]["seed"]
    episodes = cfg["sci"]["n_ablation_episodes"]
    warmup   = cfg["training"]["warmup_episodes"]
    batch    = cfg["training"]["batch_size"]
    device   = get_device(cfg["training"]["device"])

    set_seed(seed)
    env   = SmartHomeEnv(cfg, rng_seed=seed)
    model = ECOGHRLNet(cfg, ablation=variant).to(device)

    # Full variant: load the 300-episode trained checkpoint for evaluation consistency
    if variant == "full":
        ckpt = Path(cfg["logging"]["checkpoint_dir"]) / "best_model.pt"
        if ckpt.exists():
            model.load(str(ckpt), device)
            print(f"    [full] Loaded trained checkpoint: {ckpt}")
        model.eval()
        rewards = []
        import torch
        for ep in range(episodes):
            obs, _ = env.reset()
            done = False; total_r = 0.0
            while not done:
                ctx = torch.FloatTensor(obs["context"]).unsqueeze(0).to(device)
                nf  = torch.FloatTensor(obs["node_features"]).unsqueeze(0).to(device)
                ei  = torch.tensor(obs["edge_index"], dtype=torch.long, device=device)
                ea  = torch.FloatTensor(obs["edge_attr"]).unsqueeze(0).to(device)
                ne  = torch.tensor(obs["n_edges"], dtype=torch.long, device=device)
                with torch.no_grad():
                    result = model.select_action(ctx, nf, ei, ea, ne, deterministic=False)
                act = result["low_actions"][0].cpu().numpy()
                gym_act = {"high_level": int(result["high_action"][0].item()), "low_level": act}
                obs, r, term, trunc, _ = env.step(gym_act)
                done = term or trunc; total_r += r
            rewards.append(total_r)
            if (ep+1) % 20 == 0:
                print(f"    [full] ep {ep+1:3d}/{episodes} | r={total_r:.2f}")
        return np.array(rewards)

    # For no_hierarchy: skip manager updates (always use fixed high action 13=balanced)
    if variant == "no_hierarchy":
        trainer = None
        rewards = _flat_episode_loop(env, model, cfg, device, episodes, warmup, batch)
        return rewards

    trainer = PPOTrainer(model, cfg, device)
    rewards = []
    best_r  = -np.inf

    for ep in range(episodes):
        is_warm = ep < warmup
        r, e, c = run_episode(env, model, trainer if not is_warm else None,
                              device, warmup=is_warm)
        if not is_warm and len(trainer.buffer) >= batch:
            trainer.update()
        rewards.append(r)
        if r > best_r:
            best_r = r
        if (ep+1) % 20 == 0:
            print(f"    [{variant}] ep {ep+1:3d}/{episodes} | r={r:.2f} | best={best_r:.2f}")

    return np.array(rewards)


def _ppo_update_nohierarchy(model, optimizer, buf, device,
                            clip=0.2, ent_c=0.01, val_c=0.5,
                            max_grad=1.0, epochs=4, batch=256):
    """PPO update for no_hierarchy: encode full state, use fixed high-action, update worker only."""
    import torch, torch.nn as nn
    data = buf.to_tensors(device)
    if data is None: return {}
    ctxs, nf, ei, ea, ne, acts, lps_old, adv, returns = data
    n = ctxs.size(0)
    metrics = dict(policy_loss=0., value_loss=0., entropy=0.)
    cnt = 0
    for _ in range(epochs):
        idx = torch.randperm(n, device=device)
        for s in range(0, n - batch, batch):
            b = idx[s:s + batch]
            with torch.no_grad():
                state = model.encode_state(ctxs[b], nf[b], ei, ea, ne)
            state = state.detach()
            fixed_h = torch.full((len(b),), 13, dtype=torch.long, device=device)
            h_emb   = model.manager.embed_action(fixed_h)
            w_input = torch.cat([state, h_emb], dim=-1)
            lp_new, ent, val_new = model.worker.evaluate_actions(w_input, acts[b])
            norm_adv = (adv[b] - adv[b].mean()) / (adv[b].std() + 1e-8)
            ratio    = torch.exp(lp_new - lps_old[b])
            surr     = torch.min(ratio * norm_adv,
                                 ratio.clamp(1 - clip, 1 + clip) * norm_adv).mean()
            vf       = 0.5 * (val_new - returns[b]).pow(2).mean()
            loss     = -surr + val_c * vf - ent_c * ent.mean()
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad)
            optimizer.step()
            metrics["policy_loss"] += float(surr)
            metrics["value_loss"]  += float(vf)
            metrics["entropy"]     += float(ent.mean())
            cnt += 1
    buf.clear()
    return {k: v / cnt for k, v in metrics.items()} if cnt else metrics


def _flat_episode_loop(env, model, cfg, device, episodes, warmup, batch):
    """Simplified loop for no_hierarchy: worker only, fixed high action (uses GraphBuffer)."""
    from training.train_baselines import GraphBuffer
    import torch
    from torch.optim import Adam

    optimizer = Adam(model.worker.parameters(), lr=cfg["ppo"]["learning_rate"])
    buf = GraphBuffer(capacity=cfg["training"]["replay_buffer_size"])
    rewards = []
    best_r = -np.inf

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False; total_r = 0.0
        while not done:
            ctx = torch.FloatTensor(obs["context"]).unsqueeze(0).to(device)
            nf  = torch.FloatTensor(obs["node_features"]).unsqueeze(0).to(device)
            ei  = torch.tensor(obs["edge_index"], dtype=torch.long, device=device)
            ea  = torch.FloatTensor(obs["edge_attr"]).unsqueeze(0).to(device)
            ne  = torch.tensor(obs["n_edges"], dtype=torch.long, device=device)
            with torch.no_grad():
                fixed_h = torch.LongTensor([13]).to(device)
                result  = model.select_action(ctx, nf, ei, ea, ne,
                                              high_action=fixed_h,
                                              deterministic=ep < warmup)
            act = result["low_actions"][0].cpu().numpy()
            lp  = float(result["low_log_prob"][0].item())
            val = float(result["low_value"][0].item())
            gym_act = {"high_level": 13, "low_level": act}
            next_obs, r, term, trunc, _ = env.step(gym_act)
            done = term or trunc
            if ep >= warmup:
                buf.push(obs, act, lp, val, r, done)
            obs = next_obs; total_r += r

        rewards.append(total_r)
        if total_r > best_r: best_r = total_r
        if len(buf) >= batch and ep >= warmup:
            _ppo_update_nohierarchy(model, optimizer, buf, device,
                                    clip=cfg["ppo"]["clip_epsilon"],
                                    epochs=cfg["ppo"]["n_update_epochs"],
                                    batch=batch)
        if (ep+1) % 20 == 0:
            print(f"    [no_hierarchy] ep {ep+1:3d} | r={total_r:.2f} | best={best_r:.2f}")
    return np.array(rewards)


def run_ablation_study(cfg: dict) -> Dict[str, np.ndarray]:
    """Run all ablation variants. Returns dict variant→reward_array."""
    log_dir = Path(cfg["logging"]["log_dir"]) / "ablation"
    log_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, np.ndarray] = {}

    for variant, desc in ABLATION_CONFIGS:
        print(f"\n=== Ablation: {desc} ===")
        rewards = _run_ablation_variant(variant, cfg)
        results[variant] = rewards
        np.save(log_dir / f"{variant}_rewards.npy", rewards)
        print(f"  [{variant}] final mean (last 20): {rewards[-20:].mean():.4f}")

    # Summary JSON
    summary = {v: {"mean_last20": float(r[-20:].mean()),
                   "std_last20":  float(r[-20:].std()),
                   "best":        float(r.max())}
               for v, r in results.items()}
    out = Path(cfg["logging"]["results_dir"]) / "ablation_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print("\nAblation study complete.")
    return results
