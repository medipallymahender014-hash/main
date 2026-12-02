"""
Phase 2 full run: FlowSense-HRL, 5 seeds x 300 episodes (real protocol, matches
the existing paper's seed set {42,7,123,256,999} and episode budget).
Saves per-seed episode logs + summary stats to phase3_results/flowsense_full_run.json
for Phase 3's statistical comparison against the existing real baseline checkpoints.
"""
import sys, os, json, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import yaml

from training.train_flowsense import train

SEEDS = [42, 7, 123, 256, 999]
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "phase3_results", "flowsense_full_run.json")

with open(os.path.join(os.path.dirname(__file__), "..", "config", "config_sci.yaml")) as f:
    cfg = yaml.safe_load(f)

all_results = {}
t0 = time.time()

for seed in SEEDS:
    print(f"\n=== FlowSense-HRL: seed {seed} ===", flush=True)
    model, log = train(cfg, seed, cfg["training"]["episodes"], log_tag="flowsense_full")

    rewards = [r["reward"] for r in log]
    energies = [r["energy_kwh"] for r in log]
    comforts = [r["comfort_viol"] for r in log]
    durations = [r["mean_option_duration"] for r in log]

    last20 = rewards[-20:]
    all_results[str(seed)] = {
        "mean_reward_last20": float(np.mean(last20)),
        "std_reward_last20": float(np.std(last20)),
        "mean_energy_last20": float(np.mean(energies[-20:])),
        "mean_comfort_last20": float(np.mean(comforts[-20:])),
        "mean_option_duration_last20": float(np.mean(durations[-20:])),
        "all_rewards": rewards,
    }

    with open(OUT_PATH, "w") as f:
        json.dump({"seeds": all_results, "elapsed_sec": time.time() - t0, "status": "in_progress"}, f, indent=2)
    print(f"Seed {seed} done: mean_reward_last20={all_results[str(seed)]['mean_reward_last20']:.3f}", flush=True)

with open(OUT_PATH, "w") as f:
    json.dump({"seeds": all_results, "elapsed_sec": time.time() - t0, "status": "complete"}, f, indent=2)

print(f"\nAll 5 seeds complete in {time.time()-t0:.1f}s. Results: {OUT_PATH}")
