"""
Phase 2 Training: Hybrid (synthetic + online) dataset.
Optionally initializes from Phase 1 checkpoint.
"""
import argparse
import yaml
from pathlib import Path

import numpy as np
import torch

from utils.seed   import set_seed, get_device
from utils.logger import ECOGLogger
from environment.smart_home_env import SmartHomeEnv, MANAGER_INTERVAL
from models.ecog_hrlnet  import ECOGHRLNet
from training.ppo_trainer import PPOTrainer, Transition
from training.train_phase1 import run_episode


def train_phase2(cfg: dict):
    set_seed(cfg["training"]["seed"])
    device = get_device(cfg["training"]["device"])

    logger  = ECOGLogger(
        cfg["logging"]["log_dir"], "ecog_hrlnet_phase2",
        cfg["logging"]["tensorboard"]
    )
    ckpt_dir = Path(cfg["logging"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg["logging"]["results_dir"]).mkdir(parents=True, exist_ok=True)

    env   = SmartHomeEnv(cfg, rng_seed=cfg["training"]["seed"])
    model = ECOGHRLNet(cfg).to(device)

    # Load Phase 1 checkpoint if available
    p1_ckpt = cfg["training"].get("phase1_checkpoint", "")
    if cfg["training"].get("pretrain_from_phase1", False) and Path(p1_ckpt).exists():
        logger.info(f"Loading Phase 1 checkpoint from {p1_ckpt}")
        # Load with strict=False to handle context_input_dim difference (11 vs 12)
        state = torch.load(p1_ckpt, map_location=device)
        model.load_state_dict(state, strict=False)

    trainer    = PPOTrainer(model, cfg, device)
    best_reward = -np.inf
    losses      = []

    # Optionally load hybrid online data batches for supervised pre-training signal
    hybrid_loader = None
    try:
        from data.preprocessor import HybridDataLoader
        hybrid_loader = HybridDataLoader(
            synthetic_dir       = "data/phase1_synthetic",
            online_processed_dir= "data/phase2_hybrid/online_processed",
            split               = "train",
            batch_size          = cfg["training"]["batch_size"],
            synthetic_ratio     = cfg["online_data"]["synthetic_ratio"],
            seed                = cfg["training"]["seed"],
        )
        logger.info("Hybrid data loader initialized.")
    except Exception as e:
        logger.info(f"Hybrid loader not available ({e}), using env rollouts only.")

    for ep in range(cfg["training"]["episodes"]):
        warmup  = ep < cfg["training"]["warmup_episodes"]
        ep_rew, ep_eng, ep_com = run_episode(env, model, trainer, device, warmup=warmup)

        loss_metrics = {}
        if not warmup and len(trainer.buffer) >= cfg["training"]["batch_size"]:
            loss_metrics = trainer.update()

        metrics = {
            "reward":       round(ep_rew, 4),
            "energy_kwh":   round(ep_eng, 4),
            "comfort_viol": round(ep_com, 4),
            **{k: round(v, 5) for k, v in loss_metrics.items()},
        }
        logger.log_episode(ep, metrics)
        losses.append(float(loss_metrics.get("h_policy_loss", 0)))

        if ep_rew > best_reward:
            best_reward = ep_rew
            model.save(str(ckpt_dir / "best_model.pt"))

        if (ep + 1) % cfg["training"]["checkpoint_interval"] == 0:
            model.save(str(ckpt_dir / f"checkpoint_ep{ep+1:04d}.pt"))

    model.save(str(ckpt_dir / "final_model.pt"))
    np.save(f"{cfg['logging']['results_dir']}/ecog_train_losses_p2.npy", np.array(losses))
    logger.info(f"Phase 2 complete. Best reward: {best_reward:.4f}")
    logger.close()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config_phase2.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train_phase2(cfg)
