"""
C4 — Multi-seed training runner.
Trains ECOG-HRLNet with N seeds, computes mean ± std, Mann-Whitney p-values vs baselines.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats


def run_multi_seed(cfg: dict, baseline_rewards: Dict[str, np.ndarray] = None
                   ) -> Dict[str, object]:
    """Run training for each seed in cfg['sci']['seeds']. Returns stats dict."""
    from utils.seed import set_seed, get_device
    from environment.smart_home_env import SmartHomeEnv
    from models.ecog_hrlnet import ECOGHRLNet
    from training.ppo_trainer import PPOTrainer
    from training.train_phase1 import run_episode

    seeds    = cfg["sci"]["seeds"]
    episodes = cfg["training"]["episodes"]
    warmup   = cfg["training"]["warmup_episodes"]
    batch    = cfg["training"]["batch_size"]
    device   = get_device(cfg["training"]["device"])

    log_dir  = Path(cfg["logging"]["log_dir"]) / "multi_seed"
    ckpt_dir = Path(cfg["logging"]["checkpoint_dir"]) / "multi_seed"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed_rewards: Dict[int, np.ndarray] = {}

    for seed in seeds:
        print(f"\n=== Multi-seed run: seed={seed} ===")
        set_seed(seed)
        env     = SmartHomeEnv(cfg, rng_seed=seed)
        model   = ECOGHRLNet(cfg).to(device)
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
                model.save(str(ckpt_dir / f"seed{seed}_best.pt"))
            if (ep+1) % 25 == 0:
                print(f"  seed={seed} | ep {ep+1:3d} | reward={r:.2f} | best={best_r:.2f}")

        seed_rewards[seed] = np.array(rewards)
        np.save(log_dir / f"seed{seed}_rewards.npy", seed_rewards[seed])

    # ── Compute statistics ──────────────────────────────────────────────
    all_finals = np.array([v[-20:].mean() for v in seed_rewards.values()])
    stats_out = {
        "seeds":   seeds,
        "mean":    float(all_finals.mean()),
        "std":     float(all_finals.std()),
        "min":     float(all_finals.min()),
        "max":     float(all_finals.max()),
        "ci_95":   [float(all_finals.mean() - 1.96*all_finals.std()/np.sqrt(len(seeds))),
                    float(all_finals.mean() + 1.96*all_finals.std()/np.sqrt(len(seeds)))],
    }

    # Mann-Whitney U test vs each baseline
    if baseline_rewards:
        mw_results = {}
        ecog_all = np.concatenate([v[-30:] for v in seed_rewards.values()])
        for bname, brewards in baseline_rewards.items():
            stat, pval = stats.mannwhitneyu(ecog_all, brewards[-30:],
                                            alternative="greater")
            mw_results[bname] = {"statistic": float(stat), "p_value": float(pval),
                                 "significant": bool(pval < 0.05)}
        stats_out["significance_vs_baselines"] = mw_results

    out_path = Path(cfg["logging"]["results_dir"]) / "multi_seed_stats.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats_out, indent=2))
    print(f"\nMulti-seed stats: mean={stats_out['mean']:.4f} ± {stats_out['std']:.4f}")
    return {"seed_rewards": seed_rewards, "stats": stats_out}
