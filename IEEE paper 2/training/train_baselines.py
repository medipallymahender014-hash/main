"""
C2 — Train all 4 baseline models with PPO on the same environment.
Saves per-episode CSV and final checkpoint for each baseline.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from environment.smart_home_env import SmartHomeEnv
from utils.seed import set_seed, get_device


# ── Rollout buffer (flat: stores context only) ────────────────────────────────
class FlatBuffer:
    def __init__(self, capacity=8000):
        self.buf: list = []
        self.cap = capacity

    def push(self, ctx, low_act, lp, val, reward, done):
        if len(self.buf) >= self.cap:
            self.buf.pop(0)
        self.buf.append((np.array(ctx), np.array(low_act),
                         float(lp), float(val), float(reward), bool(done)))

    def clear(self): self.buf.clear()
    def __len__(self): return len(self.buf)

    def to_tensors(self, device, gamma=0.95, lam=0.95):
        n = len(self.buf)
        if n == 0: return None
        ctxs    = torch.FloatTensor(np.stack([b[0] for b in self.buf])).to(device)
        acts    = torch.LongTensor(np.stack([b[1] for b in self.buf])).to(device)
        lps_old = torch.FloatTensor([b[2] for b in self.buf]).to(device)
        vals    = torch.FloatTensor([b[3] for b in self.buf]).to(device)
        rewards = torch.FloatTensor([b[4] for b in self.buf]).to(device)
        dones   = torch.FloatTensor([float(b[5]) for b in self.buf]).to(device)
        adv = torch.zeros(n, device=device)
        g   = 0.0
        for t in reversed(range(n)):
            nv    = float(vals[t + 1]) if t + 1 < n else 0.0
            delta = rewards[t] + gamma * nv * (1 - dones[t]) - vals[t]
            g     = delta + gamma * lam * (1 - dones[t]) * g
            adv[t] = g
        return ctxs, acts, lps_old, adv, adv + vals


# ── Rollout buffer (graph: stores full obs) ───────────────────────────────────
class GraphBuffer:
    def __init__(self, capacity=8000):
        self.buf: list = []
        self.cap = capacity

    def push(self, obs, low_act, lp, val, reward, done):
        self.buf.append((
            np.array(obs["context"]),
            np.array(obs["node_features"]),
            np.array(obs["edge_index"]),
            np.array(obs["edge_attr"]),
            int(obs["n_edges"][0]),
            np.array(low_act), float(lp), float(val),
            float(reward), bool(done),
        ))
        if len(self.buf) > self.cap:
            self.buf.pop(0)

    def clear(self): self.buf.clear()
    def __len__(self): return len(self.buf)

    def to_tensors(self, device, gamma=0.95, lam=0.95):
        n = len(self.buf)
        if n == 0: return None
        ctxs  = torch.FloatTensor(np.stack([b[0] for b in self.buf])).to(device)
        nf    = torch.FloatTensor(np.stack([b[1] for b in self.buf])).to(device)
        ei    = torch.LongTensor(self.buf[0][2]).to(device)
        ea    = torch.FloatTensor(self.buf[0][3]).to(device)
        ne    = torch.LongTensor([self.buf[0][4]]).to(device)
        acts  = torch.LongTensor(np.stack([b[5] for b in self.buf])).to(device)
        lps_old = torch.FloatTensor([b[6] for b in self.buf]).to(device)
        vals  = torch.FloatTensor([b[7] for b in self.buf]).to(device)
        rewards = torch.FloatTensor([b[8] for b in self.buf]).to(device)
        dones   = torch.FloatTensor([float(b[9]) for b in self.buf]).to(device)
        adv = torch.zeros(n, device=device)
        g   = 0.0
        for t in reversed(range(n)):
            nv    = float(vals[t + 1]) if t + 1 < n else 0.0
            delta = rewards[t] + gamma * nv * (1 - dones[t]) - vals[t]
            g     = delta + gamma * lam * (1 - dones[t]) * g
            adv[t] = g
        return ctxs, nf, ei, ea, ne, acts, lps_old, adv, adv + vals


# ── Generic PPO update (flat: context only) ───────────────────────────────────
def _ppo_update_flat(model, optimizer, buf, device,
                     clip=0.2, ent_c=0.01, val_c=0.5,
                     max_grad=1.0, epochs=4, batch=256):
    data = buf.to_tensors(device)
    if data is None: return {}
    ctxs, acts, lps_old, adv, returns = data
    n   = ctxs.size(0)
    cnt = 0
    metrics = dict(policy_loss=0., value_loss=0., entropy=0.)
    for _ in range(epochs):
        idx = torch.randperm(n, device=device)
        for s in range(0, n - batch, batch):
            b = idx[s:s + batch]
            lp_new, ent, val_new = model.evaluate_actions(ctxs[b], acts[b])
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


# ── PPO update (graph-aware) ──────────────────────────────────────────────────
def _ppo_update_graph(model, optimizer, buf, device,
                      clip=0.2, ent_c=0.01, val_c=0.5,
                      max_grad=1.0, epochs=4, batch=256):
    data = buf.to_tensors(device)
    if data is None: return {}
    ctxs, nf, ei, ea, ne, acts, lps_old, adv, returns = data
    n   = ctxs.size(0)
    cnt = 0
    metrics = dict(policy_loss=0., value_loss=0., entropy=0.)
    for _ in range(epochs):
        idx = torch.randperm(n, device=device)
        for s in range(0, n - batch, batch):
            b = idx[s:s + batch]
            lp_new, ent, val_new = model.evaluate_actions(
                ctxs[b], nf[b], ei, ea, acts[b], ne)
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


# ── Episode runners ───────────────────────────────────────────────────────────
def _run_flat(env, model, buf, device, warmup=False):
    obs, _ = env.reset()
    done   = False
    total_r = total_e = total_c = 0.0
    while not done:
        ctx = torch.FloatTensor(obs["context"]).unsqueeze(0).to(device)
        with torch.no_grad():
            if warmup:
                act = env.action_space.sample()["low_level"]
                lp  = 0.0; val = 0.0
            else:
                acts_t, lp_t, val_t = model.select_action(ctx)
                act = acts_t[0].cpu().numpy()
                lp  = float(lp_t[0]); val = float(val_t[0])
        next_obs, r, term, trunc, info = env.step({"high_level": 13, "low_level": act})
        done = term or trunc
        if not warmup:
            buf.push(obs["context"], act, lp, val, r, done)
        obs = next_obs
        total_r += r; total_e += info["energy_kwh"]; total_c += info["comfort_viol"]
    return total_r, total_e, total_c


def _run_graph(env, model, buf, device, warmup=False):
    obs, _ = env.reset()
    done   = False
    total_r = total_e = total_c = 0.0
    while not done:
        def _t(x, dt=torch.float32):
            return torch.tensor(x, dtype=dt, device=device).unsqueeze(0)
        ctx = _t(obs["context"])
        nf  = _t(obs["node_features"])
        ei  = torch.tensor(obs["edge_index"], dtype=torch.long, device=device)
        ea  = _t(obs["edge_attr"])
        ne  = torch.tensor(obs["n_edges"], dtype=torch.long, device=device)
        with torch.no_grad():
            if warmup:
                act = env.action_space.sample()["low_level"]
                lp  = 0.0; val = 0.0
            else:
                acts_t, lp_t, val_t = model.select_action(ctx, nf, ei, ea, ne)
                act = acts_t[0].cpu().numpy()
                lp  = float(lp_t[0]); val = float(val_t[0])
        next_obs, r, term, trunc, info = env.step({"high_level": 13, "low_level": act})
        done = term or trunc
        if not warmup:
            buf.push(obs, act, lp, val, r, done)
        obs = next_obs
        total_r += r; total_e += info["energy_kwh"]; total_c += info["comfort_viol"]
    return total_r, total_e, total_c


# ── Train one baseline ────────────────────────────────────────────────────────
def _train_one(name, model, env, cfg, device, log_dir, ckpt_dir, is_graph):
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    episodes = cfg["sci"]["n_baseline_episodes"]
    warmup   = cfg["training"]["warmup_episodes"]
    batch    = cfg["training"]["batch_size"]
    pc       = cfg["ppo"]

    optimizer = Adam(model.parameters(), lr=pc["learning_rate"],
                     weight_decay=pc.get("weight_decay", 1e-5))
    buf = GraphBuffer(cfg["training"]["replay_buffer_size"]) if is_graph \
          else FlatBuffer(cfg["training"]["replay_buffer_size"])

    csv_path = log_dir / f"{name}_metrics.csv"
    fh = open(csv_path, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=["episode","reward","energy_kwh",
                                         "comfort_viol","policy_loss","value_loss"])
    wr.writeheader()

    rewards = []; best_r = -np.inf

    for ep in range(episodes):
        is_warm = ep < warmup
        if is_graph:
            r, e, c = _run_graph(env, model, buf, device, warmup=is_warm)
        else:
            r, e, c = _run_flat(env, model, buf, device, warmup=is_warm)

        loss_m = {}
        if not is_warm and len(buf) >= batch:
            if is_graph:
                loss_m = _ppo_update_graph(
                    model, optimizer, buf, device,
                    clip=pc["clip_epsilon"], ent_c=pc["entropy_coef"],
                    val_c=pc["value_loss_coef"], max_grad=pc["max_grad_norm"],
                    epochs=pc["n_update_epochs"], batch=batch)
            else:
                loss_m = _ppo_update_flat(
                    model, optimizer, buf, device,
                    clip=pc["clip_epsilon"], ent_c=pc["entropy_coef"],
                    val_c=pc["value_loss_coef"], max_grad=pc["max_grad_norm"],
                    epochs=pc["n_update_epochs"], batch=batch)

        rewards.append(r)
        wr.writerow({"episode": ep, "reward": round(r, 4),
                     "energy_kwh": round(e, 4), "comfort_viol": round(c, 4),
                     "policy_loss": round(loss_m.get("policy_loss", 0), 5),
                     "value_loss":  round(loss_m.get("value_loss", 0), 5)})
        fh.flush()

        if r > best_r:
            best_r = r
            torch.save(model.state_dict(), ckpt_dir / f"{name}_best.pt")

        if (ep + 1) % 10 == 0:
            print(f"  [{name}] ep {ep+1:3d}/{episodes} | r={r:.2f} | best={best_r:.2f}")

    fh.close()
    torch.save(model.state_dict(), ckpt_dir / f"{name}_final.pt")
    print(f"  [{name}] done — best: {best_r:.4f}")
    return np.array(rewards)


# ── Main entry point ──────────────────────────────────────────────────────────
def train_all_baselines(cfg: dict) -> Dict[str, np.ndarray]:
    seed   = cfg["training"]["seed"]
    device = get_device(cfg["training"]["device"])
    set_seed(seed)

    log_dir  = Path(cfg["logging"]["log_dir"]) / "baselines"
    ckpt_dir = Path(cfg["logging"]["checkpoint_dir"]) / "baselines"
    res_dir  = Path(cfg["logging"]["results_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    from models.baselines.rule_based          import RuleBasedController
    from models.baselines.flat_rl             import FlatRLPolicy
    from models.baselines.context_adaptive_rl import ContextAdaptivePolicy
    from models.baselines.graph_aware_rl      import GraphAwarePolicy

    all_rewards: Dict[str, np.ndarray] = {}

    # ── 1. Rule-based (no training, direct evaluation) ─────────────────
    print("\n=== Baseline: rule_based (evaluation only) ===")
    rb_model = RuleBasedController()
    rewards  = []
    env      = SmartHomeEnv(cfg, rng_seed=seed)
    obs, _   = env.reset()
    for ep in range(cfg["sci"]["n_baseline_episodes"]):
        obs, _ = env.reset()
        done   = False; total_r = 0.0
        while not done:
            act  = rb_model.select_action_numpy(obs)
            obs, r, term, trunc, _ = env.step(act)
            done = term or trunc; total_r += r
        rewards.append(total_r)
        if (ep + 1) % 20 == 0:
            print(f"  [rule_based] ep {ep+1:3d} | r={total_r:.2f}")
    all_rewards["rule_based"] = np.array(rewards)
    np.save(log_dir / "rule_based_rewards.npy", all_rewards["rule_based"])

    # ── 2. Flat RL ─────────────────────────────────────────────────────
    print("\n=== Baseline: flat_rl ===")
    env  = SmartHomeEnv(cfg, rng_seed=seed)
    mdl  = FlatRLPolicy().to(device)
    all_rewards["flat_rl"] = _train_one(
        "flat_rl", mdl, env, cfg, device, log_dir, ckpt_dir, is_graph=False)

    # ── 3. Context-Adaptive ────────────────────────────────────────────
    print("\n=== Baseline: context_adaptive ===")
    env  = SmartHomeEnv(cfg, rng_seed=seed)
    mdl  = ContextAdaptivePolicy().to(device)
    all_rewards["context_adaptive"] = _train_one(
        "context_adaptive", mdl, env, cfg, device, log_dir, ckpt_dir, is_graph=False)

    # ── 4. Graph-Aware ─────────────────────────────────────────────────
    print("\n=== Baseline: graph_aware ===")
    env  = SmartHomeEnv(cfg, rng_seed=seed)
    mdl  = GraphAwarePolicy(cfg).to(device)
    all_rewards["graph_aware"] = _train_one(
        "graph_aware", mdl, env, cfg, device, log_dir, ckpt_dir, is_graph=True)

    # ── Summary ────────────────────────────────────────────────────────
    summary = {k: {"mean": float(v.mean()), "std": float(v.std()),
                   "best": float(v.max()),
                   "mean_last20": float(v[-20:].mean())}
               for k, v in all_rewards.items()}
    (res_dir / "baselines_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nBaseline training complete.")
    for name, s in summary.items():
        print(f"  {name:20s}: mean={s['mean']:.2f}  best={s['best']:.2f}")
    return all_rewards
