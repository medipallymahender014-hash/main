"""
Rerun Flat PPO baseline for 200 episodes (matching the other 3 graph x hierarchy
ablation configs) so Table VII's training-reward comparison uses an equal budget.
Saved to a SEPARATE log/checkpoint path so the original 150-episode flat_rl_best.pt
(used by Table VI's 30-episode stochastic evaluation) is untouched.
"""
import os, sys, copy
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, r"C:\Users\kalya\PD\IOT_coDE")
os.chdir(r"C:\Users\kalya\PD\IOT_coDE")

import yaml
import numpy as np
from pathlib import Path

from utils.seed import set_seed, get_device
from environment.smart_home_env import SmartHomeEnv
from models.baselines.flat_rl import FlatRLPolicy
from training.train_baselines import _train_one

with open("config/config_sci.yaml") as f:
    cfg = yaml.safe_load(f)

cfg = copy.deepcopy(cfg)
cfg["sci"]["n_baseline_episodes"] = 200  # match ablation budget

seed = cfg["training"]["seed"]
set_seed(seed)
device = get_device(cfg["training"]["device"])

log_dir = Path("logs/sci/baselines_200ep")
ckpt_dir = Path("checkpoints/sci/baselines_200ep")

env = SmartHomeEnv(cfg, rng_seed=seed)
mdl = FlatRLPolicy().to(device)

rewards = _train_one("flat_rl_200ep", mdl, env, cfg, device, log_dir, ckpt_dir, is_graph=False)

last20 = rewards[-20:]
print(f"\nFlat PPO (200 episodes) last-20 training reward: mean={last20.mean():.4f} std={last20.std():.4f}")
np.save("results/sci/flat_ppo_200ep_rewards.npy", rewards)
with open("results/sci/flat_ppo_200ep_summary.json", "w") as f:
    import json
    json.dump({"episodes": 200, "mean_last20": float(last20.mean()),
                "std_last20": float(last20.std()), "best": float(rewards.max())}, f, indent=2)
print("Saved results/sci/flat_ppo_200ep_summary.json")
