import json
import uuid

NB_PATH = r"C:\Users\kalya\PD\IOT_ipynb_f\ieee_iot\ECOG_HRLNet_IEEE_CONFERENCE.ipynb"
PART1 = NB_PATH + ".part1.json"
IOT_CODE = r"C:\Users\kalya\PD\IOT_coDE"


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


with open(PART1, "r", encoding="utf-8") as f:
    nb = json.load(f)

cells = nb["cells"]

# ============================================================================
cells.append(md("""## 5. Path B -- Real SmartHomeEnv, Appliance Model, and PPO Infrastructure

Imported directly from `environment/` and `training/`: `SmartHomeEnv` (16 real appliance
state machines, real 24-hourly TOU price schedule, real reward function
`-(alpha*energy + beta*comfort + gamma_peak*peak_penalty)`), `ECOGHRLNet` (the real PPO
policy -- Manager/Worker, plain-concatenation fusion, no gate), and the real baseline
policies (`rule_based`, `flat_rl`, `context_adaptive_rl`, `graph_aware_rl`)."""))
cells.append(code('''import yaml
from environment.smart_home_env import SmartHomeEnv, MANAGER_INTERVAL
from environment.appliance_model import APPLIANCE_SPECS
from training.train_phase1 import _obs_to_tensors
from models.baselines.rule_based import RuleBasedController
from models.baselines.flat_rl import FlatRLPolicy
from models.baselines.context_adaptive_rl import ContextAdaptivePolicy
from models.baselines.graph_aware_rl import GraphAwarePolicy

with open("config/config_sci.yaml") as f:
    cfg_sci = yaml.safe_load(f)
print("Real PPO/reward/simulation hyperparameters (config/config_sci.yaml):")
print(yaml.dump({"ppo": cfg_sci["ppo"], "reward": cfg_sci["reward"],
                  "training": {k: cfg_sci["training"][k] for k in
                               ["episodes", "batch_size", "replay_buffer_size", "seed"]}},
                 default_flow_style=False))

print("16 real appliance power ratings (environment/appliance_model.py):")
for spec in APPLIANCE_SPECS:
    print(f"  {spec.name:16s} LOW={spec.power_low_w:5.0f} W  FULL={spec.power_full_w:6.0f} W  "
          f"priority={spec.priority}  comfort_weight={spec.comfort_weight}")'''))
cells.append(code('''print("=== SmartHomeEnv.step (real reward/energy/comfort computation) ===")
print(inspect.getsource(SmartHomeEnv.step))'''))

# ============================================================================
cells.append(md("""## 6. Real 30-Episode Stochastic Energy-Optimization Evaluation (Table VI)

Loads the actual trained checkpoints from `checkpoints/sci/` (the same checkpoints used to
generate the paper's Table VI) and rolls out each of the 5 policies for 30 fresh episodes
with **stochastic action sampling** (matching how the baseline policies' `select_action_numpy`
methods already sample, so all 5 methods are compared on equal footing -- an earlier,
deterministic-vs-stochastic evaluation mismatch was caught and fixed during paper
preparation). No fabricated multipliers, no reward-threshold pseudo-labels."""))
cells.append(code('''N_EVAL_EPISODES = 30
CKPT = "checkpoints/sci"

def rollout(seed_base, action_fn):
    rewards, energies, comforts, peaks = [], [], [], []
    for ep in range(N_EVAL_EPISODES):
        env = SmartHomeEnv(cfg_sci, rng_seed=seed_base + ep)
        obs, _ = env.reset(seed=seed_base + ep)
        done = False; ep_r = ep_e = ep_c = 0.0; ep_peak = 0.0; step = 0
        while not done:
            action = action_fn(obs, step)
            obs, r, term, trunc, info = env.step(action)
            done = term or trunc
            ep_r += r; ep_e += info["energy_kwh"]; ep_c += info["comfort_viol"]
            ep_peak = max(ep_peak, info["total_power_kw"]); step += 1
        rewards.append(ep_r); energies.append(ep_e); comforts.append(ep_c); peaks.append(ep_peak)
    return map(np.array, (rewards, energies, comforts, peaks))

def summarize(name, r, e, c, p):
    return {"method": name,
            "reward_mean": round(float(r.mean()), 3), "reward_std": round(float(r.std()), 3),
            "energy_kwh_mean": round(float(e.mean()), 3), "energy_kwh_std": round(float(e.std()), 3),
            "comfort_viol_mean": round(float(c.mean()), 3), "comfort_viol_std": round(float(c.std()), 3),
            "peak_kw_mean": round(float(p.mean()), 3), "peak_kw_std": round(float(p.std()), 3)}

results_table_vi = []

ctrl = RuleBasedController()
r, e, c, p = rollout(9000, lambda obs, step: ctrl.select_action(obs, step))
results_table_vi.append(summarize("Rule-Based Heuristic", r, e, c, p))

flat_model = FlatRLPolicy().to(DEVICE)
flat_model.load_state_dict(torch.load(f"{CKPT}/baselines/flat_rl_best.pt", map_location=DEVICE))
flat_model.eval()
r, e, c, p = rollout(9001, lambda obs, step: flat_model.select_action_numpy(obs))
results_table_vi.append(summarize("Flat PPO (single-policy)", r, e, c, p))

ctx_model = ContextAdaptivePolicy().to(DEVICE)
ctx_model.load_state_dict(torch.load(f"{CKPT}/baselines/context_adaptive_best.pt", map_location=DEVICE))
ctx_model.eval()
r, e, c, p = rollout(9002, lambda obs, step: ctx_model.select_action_numpy(obs))
results_table_vi.append(summarize("Context-Adaptive RL", r, e, c, p))

graph_model = GraphAwarePolicy(cfg_sci).to(DEVICE)
graph_model.load_state_dict(torch.load(f"{CKPT}/baselines/graph_aware_best.pt", map_location=DEVICE))
graph_model.eval()
r, e, c, p = rollout(9003, lambda obs, step: graph_model.select_action_numpy(obs))
results_table_vi.append(summarize("Graph-Aware RL (no hierarchy)", r, e, c, p))

ecog_model = ECOGHRLNet(cfg_sci).to(DEVICE)
ecog_model.load(f"{CKPT}/best_model.pt", DEVICE)
ecog_model.eval()
_state = {"h_act": 0}
def ecog_action_fn(obs, step):
    ctx, nf, ei, ea, ne = _obs_to_tensors(obs, DEVICE)
    with torch.no_grad():
        res = ecog_model.select_action(ctx, nf, ei, ea, ne, deterministic=False)
    if step % MANAGER_INTERVAL == 0:
        _state["h_act"] = int(res["high_action"][0].item())
    return {"high_level": _state["h_act"], "low_level": res["low_actions"][0].cpu().numpy()}
r, e, c, p = rollout(9004, ecog_action_fn)
results_table_vi.append(summarize("ECOG-HRLNet (Proposed)", r, e, c, p))

print(f"\\nTable VI (this run, {N_EVAL_EPISODES} fresh stochastic episodes per method):")
for row in results_table_vi:
    print(f"  {row[\'method\']:32s} reward={row[\'reward_mean\']:8.3f}+-{row[\'reward_std\']:.3f}  "
          f"energy={row[\'energy_kwh_mean\']:8.3f}+-{row[\'energy_kwh_std\']:.3f} kWh  "
          f"comfort={row[\'comfort_viol_mean\']:6.3f}+-{row[\'comfort_viol_std\']:.3f}  "
          f"peak={row[\'peak_kw_mean\']:7.3f}+-{row[\'peak_kw_std\']:.3f} kW")'''))

# ============================================================================
cells.append(md("""## 7. Real Ablation Study and 5-Seed Convergence Statistics (loaded, not retrained)

These come from a prior full real training run of this same codebase (5 ablation configs x
200 episodes, and 5 independent seeds x 200 episodes) saved at `results/sci/*.json`.
Retraining all of this live would take on the order of hours, so it is loaded here rather
than rerun -- but it is the real output of the real training scripts
(`training/ablation_runner.py`, `training/multi_seed_runner.py`), not a fabricated or
hand-typed number."""))
cells.append(code('''with open("results/sci/ablation_summary.json") as f:
    ablation_summary = json.load(f)
with open("results/sci/multi_seed_stats.json") as f:
    multi_seed_stats = json.load(f)

print("Real ablation study (mean reward, last 20 of 200 training episodes):")
print(json.dumps(ablation_summary, indent=2))
print("\\nReal 5-seed convergence statistics:")
print(json.dumps(multi_seed_stats, indent=2))'''))

# ============================================================================
cells.append(md("## 8. Real Edge-Deployment Latency Profiling (live CPU measurement)"))
cells.append(code('''ecog_cpu = ECOGHRLNet(cfg_sci).to("cpu")
ecog_cpu.load(f"{CKPT}/best_model.pt", torch.device("cpu"))
ecog_cpu.eval()

env_probe = SmartHomeEnv(cfg_sci, rng_seed=1)
obs_probe, _ = env_probe.reset(seed=1)
ctx, nf, ei, ea, ne = _obs_to_tensors(obs_probe, torch.device("cpu"))

with torch.no_grad():
    for _ in range(20):
        ecog_cpu.select_action(ctx, nf, ei, ea, ne, deterministic=True)
    trial_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(50):
            ecog_cpu.select_action(ctx, nf, ei, ea, ne, deterministic=True)
        t1 = time.perf_counter()
        trial_ms.append((t1 - t0) / 50 * 1000.0)

n_params_full = sum(p.numel() for p in ecog_cpu.parameters())
edge_latency_ms = float(np.median(trial_ms))
print(f"ECOG-HRLNet (config_sci scale) parameters: {n_params_full:,}")
print(f"CPU inference latency trials (ms): {[round(v, 3) for v in trial_ms]} -> median {edge_latency_ms:.3f} ms")'''))

# ============================================================================
cells.append(md("""## 9. Consolidated Summary and Reconciliation with `iot_IEEE.docx`

Compares this notebook's own freshly-generated numbers against the numbers currently cited
in the paper. Small differences are expected and disclosed (different random draws during
retraining/re-evaluation) -- never silently overwritten to force a match."""))
cells.append(code('''PAPER_TABLE_V = {
    "Rule-Based":               {"accuracy": 62.56, "mcc": 0.2751},
    "Context-Only MLP":         {"accuracy": 95.64, "mcc": 0.9132},
    "Context+GRU (ablation)":   {"accuracy": 96.49, "mcc": 0.9316},
    "Proposed (Gated CGRU+GAT)":{"accuracy": 96.52, "mcc": 0.9311},
}
PAPER_TABLE_VI = {
    "Rule-Based Heuristic":            {"reward": -140.468, "energy_kwh": 412.997, "comfort_viol": 22.530, "peak_kw": 28.130},
    "Flat PPO (single-policy)":        {"reward": -28.258,  "energy_kwh": 150.101, "comfort_viol": 0.450,  "peak_kw": 10.123},
    "Context-Adaptive RL":             {"reward": -45.589,  "energy_kwh": 189.461, "comfort_viol": 1.995,  "peak_kw": 14.751},
    "Graph-Aware RL (no hierarchy)":   {"reward": -43.159,  "energy_kwh": 183.224, "comfort_viol": 2.775,  "peak_kw": 14.580},
    "ECOG-HRLNet (Proposed)":          {"reward": -16.369,  "energy_kwh": 119.312, "comfort_viol": 0.045,  "peak_kw": 6.968},
}

this_run_table_v = {
    "Rule-Based":                {"accuracy": round(rule_metrics["accuracy"] * 100, 2), "mcc": round(rule_metrics["mcc"], 4)},
    "Context-Only MLP":          {"accuracy": round(mlp_metrics["accuracy"] * 100, 2), "mcc": round(mlp_metrics["mcc"], 4)},
    "Context+GRU (ablation)":    {"accuracy": round(gru_metrics["accuracy"] * 100, 2), "mcc": round(gru_metrics["mcc"], 4)},
    "Proposed (Gated CGRU+GAT)": {"accuracy": round(proposed_metrics["accuracy"] * 100, 2), "mcc": round(proposed_metrics["mcc"], 4)},
}
this_run_table_vi = {row["method"]: {"reward": row["reward_mean"], "energy_kwh": row["energy_kwh_mean"],
                                      "comfort_viol": row["comfort_viol_mean"], "peak_kw": row["peak_kw_mean"]}
                     for row in results_table_vi}

def reconcile(paper, mine, keys):
    out = {}
    for name in paper:
        out[name] = {}
        for k in keys:
            pv, mv = paper[name][k], mine.get(name, {}).get(k)
            diff = None if mv is None else round(mv - pv, 4)
            out[name][k] = {"paper": pv, "this_run": mv, "diff": diff}
    return out

reconciliation_table_v = reconcile(PAPER_TABLE_V, this_run_table_v, ["accuracy", "mcc"])
reconciliation_table_vi = reconcile(PAPER_TABLE_VI, this_run_table_vi, ["reward", "energy_kwh", "comfort_viol", "peak_kw"])

final_summary_ieee_full = {
    "generated_at": datetime.datetime.now().isoformat(),
    "device": str(DEVICE),
    "paper": "iot_IEEE.docx -- An Edge-Based Graph Hierarchical Reinforcement Learning "
             "Framework for Smart Home Energy Optimization",
    "provenance": "Full real pipeline: all models/environment/training code imported "
                  "directly from IOT_coDE (same codebase that produced the paper's numbers). "
                  "Table V and Table VI are freshly retrained/re-evaluated in this session; "
                  "the ablation study and 5-seed statistics are loaded from a prior real full "
                  "training run (retraining live would take hours) -- disclosed above, not "
                  "silently presented as freshly generated.",
    "table_v_reconciliation_vs_paper": reconciliation_table_v,
    "table_vi_reconciliation_vs_paper": reconciliation_table_vi,
    "real_ablation_summary": ablation_summary,
    "real_multi_seed_stats": multi_seed_stats,
    "edge_profile_this_run": {"n_parameters": n_params_full, "median_latency_ms": edge_latency_ms},
    "param_count_disclosure": (
        "311,544 parameters = the smaller UCI classification backbone (this run's own count: "
        f"{proposed_metrics[\'n_model_parameters\']:,}); 1.28M parameters = the complete "
        f"Manager-Worker PPO architecture at the config_sci scale (this run's own count: {n_params_full:,})."
    ),
}
with open(os.path.join(OUT_DIR, "results", "final_summary_full.json"), "w") as f:
    json.dump(final_summary_ieee_full, f, indent=2)
print(json.dumps(final_summary_ieee_full, indent=2))'''))

nb["cells"] = cells
with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Wrote final notebook with", len(cells), "cells to", NB_PATH)
