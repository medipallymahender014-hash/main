"""
Generic Hierarchical PPO baseline (Deep-Learning Related-Work Baseline Reproduction).

Represents the general class of 2-level actor-critic HRL schemes used by
Lee & Choi (2020, Sensors 20(7):2157), Wong et al. (2022, arXiv:2209.08112),
and Singh & Panigrahi (2025, IEEE) -- none of which use option-critic
termination or a field-driven signal. None of those papers' exact
code/environment is available, so this is a faithful-spirit
reimplementation: same Manager/Worker PPO architecture already used
throughout this project (ECOGHRLNet + PPOTrainer), with a GENERIC
termination rule that is neither the original fixed-60-min clock nor
option-critic/field-driven.

Chosen termination rule: fixed-probability stochastic termination,
p = 1/MANAGER_INTERVAL per step (same expected re-decision interval as the
original fixed clock, in expectation ~60 steps), independent of state or
field. This is the standard "no learned termination" baseline used in the
options literature when comparing against a system that DOES learn
termination (here, FlowSense-HRL's option-critic). It isolates "generic
stochastic re-decision" from both "fixed deterministic clock" and "learned
termination" -- the two conditions FlowSense-HRL is already compared
against in training/rerun_problems_4_5.py.

Same 5 seeds, same reduced N_EPISODES=30/seed budget as
rerun_problems_4_5.py, for direct comparability with FlowSense-HRL's
already-saved results in phase3_results/problems_4_5_rerun.json.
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

SEEDS = [42, 7, 123, 256, 999]
N_EPISODES = 30
WARMUP = 5
TERMINATION_PROB = 1.0 / MANAGER_INTERVAL
OUT = Path("phase3_results/baseline_generic_hrl.json")


def _obs_to_tensors(obs, device):
    def _t(x, dtype=torch.float32):
        return torch.tensor(x, dtype=dtype, device=device).unsqueeze(0)
    return (
        _t(obs["context"]), _t(obs["node_features"]),
        torch.tensor(obs["edge_index"], dtype=torch.long, device=device),
        _t(obs["edge_attr"]),
        torch.tensor(obs["n_edges"], dtype=torch.long, device=device),
    )


def run_episode_generic_hrl(env, model, trainer, device, warmup, rng):
    obs, _ = env.reset()
    done = False
    total_reward = total_energy = total_comfort = 0.0
    ep_h_action = 0
    step = 0
    option_durations = []
    cur_duration = 0
    terminations = 0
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

        terminate = (step == 0) or (rng.random() < TERMINATION_PROB)
        if terminate:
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
        step += 1

    if cur_duration > 0:
        option_durations.append(cur_duration)

    return {
        "reward": total_reward, "energy_kwh": total_energy, "comfort_viol": total_comfort,
        "n_terminations": terminations,
        "mean_option_duration": float(np.mean(option_durations)) if option_durations else float(step),
    }


def run_variant(cfg, seed):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device(cfg["training"]["device"])
    env = SmartHomeEnv(cfg, rng_seed=seed)
    model = ECOGHRLNet(cfg).to(device)
    trainer = PPOTrainer(model, cfg, device)
    rewards, energies, comforts, durations, term_counts = [], [], [], [], []
    for ep in range(N_EPISODES):
        warmup = ep < WARMUP
        res = run_episode_generic_hrl(env, model, trainer, device, warmup, rng)
        if not warmup and len(trainer.buffer) >= min(cfg["training"]["batch_size"], 64):
            trainer.update()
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

    results = {
        "n_episodes": N_EPISODES, "warmup": WARMUP, "seeds": SEEDS,
        "termination_rule": f"fixed-probability stochastic, p=1/{MANAGER_INTERVAL} per step "
                             f"(expected duration matches the original fixed-clock baseline's "
                             f"{MANAGER_INTERVAL}-step interval, but re-decision timing is "
                             f"stochastic and state-/field-independent)",
        "represents": "Lee & Choi 2020 (Sensors 20(7):2157); Wong et al. 2022 (arXiv:2209.08112); "
                       "Singh & Panigrahi 2025 (IEEE) -- faithful-spirit reimplementation of their "
                       "generic 2-level actor-critic HRL class on this project's own environment, "
                       "not a reproduction of their original code/environment.",
        "seed_results": {},
    }
    t0 = time.time()
    for seed in SEEDS:
        t_seed = time.time()
        out = run_variant(cfg, seed)
        out["last10_summary"] = summarize(out["rewards"])
        results["seed_results"][str(seed)] = out
        print(f"seed {seed}: mean_last10={out['last10_summary']['mean']:.3f} "
              f"({time.time()-t_seed:.1f}s)", flush=True)
        OUT.parent.mkdir(exist_ok=True)
        with open(OUT, "w") as f:
            json.dump(results, f, indent=1)
    results["elapsed_sec"] = time.time() - t0
    results["status"] = "complete"
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)
    print(f"DONE in {results['elapsed_sec']:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
