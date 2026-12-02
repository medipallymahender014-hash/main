import json
import uuid

NB_PATH = r"C:\Users\kalya\PD\STAGE_Net_Colab\STAGE_Net_Full_Colab.ipynb"


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)
cells = nb["cells"]

# ============================================================================
cells.append(md("""## 14. Table VI -- 30-Episode Stochastic Post-Training Evaluation

All 5 models were just trained from scratch above (no checkpoints). Each is now
rolled out for 30 fresh stochastic-policy episodes, matching the real paper
methodology."""))
cells.append(code('''N_EVAL_EPISODES = 30

def rollout(seed_base, action_fn):
    rewards, energies, comforts, peaks = [], [], [], []
    for ep in range(N_EVAL_EPISODES):
        env = SmartHomeEnv(CFG_SCI, rng_seed=seed_base + ep)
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
    return {"method": name, "reward_mean": round(float(r.mean()), 3), "reward_std": round(float(r.std()), 3),
            "energy_kwh_mean": round(float(e.mean()), 3), "energy_kwh_std": round(float(e.std()), 3),
            "comfort_viol_mean": round(float(c.mean()), 3), "comfort_viol_std": round(float(c.std()), 3),
            "peak_kw_mean": round(float(p.mean()), 3), "peak_kw_std": round(float(p.std()), 3)}

results_table_vi = []
ctrl = RuleBasedController()
r, e, c, p = rollout(9000, lambda obs, step: ctrl.select_action(obs, step))
results_table_vi.append(summarize("Rule-Based Heuristic", r, e, c, p))

flat_model.eval()
r, e, c, p = rollout(9001, lambda obs, step: flat_model.select_action_numpy(obs))
results_table_vi.append(summarize("Flat PPO (single-policy)", r, e, c, p))

ctx_model.eval()
r, e, c, p = rollout(9002, lambda obs, step: ctx_model.select_action_numpy(obs))
results_table_vi.append(summarize("Context-Adaptive RL", r, e, c, p))

graph_model.eval()
r, e, c, p = rollout(9003, lambda obs, step: graph_model.select_action_numpy(obs))
results_table_vi.append(summarize("Graph-Aware RL (no hierarchy)", r, e, c, p))

stage_model.eval()
_state = {"h_act": 13}
def stage_action_fn(obs, step):
    ctx, nf, ei, ea, ne = _obs_to_tensors(obs, DEVICE)
    with torch.no_grad():
        res = stage_model.select_action(ctx, nf, ei, ea, ne, deterministic=False)
    if step % MANAGER_INTERVAL == 0:
        _state["h_act"] = int(res["high_action"][0].item())
    return {"high_level": _state["h_act"], "low_level": res["low_actions"][0].cpu().numpy()}
r, e, c, p = rollout(9004, stage_action_fn)
results_table_vi.append(summarize("STAGE-Net (Proposed)", r, e, c, p))

print(f"\\nTable VI (this run, {N_EVAL_EPISODES} fresh stochastic episodes per method, all trained from scratch):")
for row in results_table_vi:
    print(f"  {row[\'method\']:32s} reward={row[\'reward_mean\']:8.3f}+-{row[\'reward_std\']:.3f}  "
          f"energy={row[\'energy_kwh_mean\']:8.3f}+-{row[\'energy_kwh_std\']:.3f} kWh  "
          f"comfort={row[\'comfort_viol_mean\']:6.3f}+-{row[\'comfort_viol_std\']:.3f}  "
          f"peak={row[\'peak_kw_mean\']:7.3f}+-{row[\'peak_kw_std\']:.3f} kW")'''))

# ============================================================================
cells.append(md("## 15. Fig. 6 -- Energy-Cost vs. Comfort / Peak-Demand Trade-off (real, this run)"))
cells.append(code('''_colors = {"Rule-Based Heuristic": "#a63333", "Flat PPO (single-policy)": "#c9720a",
           "Context-Adaptive RL": "#8a3fa0", "Graph-Aware RL (no hierarchy)": "#2c5f8a",
           "STAGE-Net (Proposed)": "#2f7d4f"}
_markers = {"Rule-Based Heuristic": "s", "Flat PPO (single-policy)": "^",
            "Context-Adaptive RL": "D", "Graph-Aware RL (no hierarchy)": "v", "STAGE-Net (Proposed)": "o"}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for row in results_table_vi:
    name = row["method"]; c_, m_ = _colors[name], _markers[name]
    axes[0].scatter(row["energy_kwh_mean"], row["comfort_viol_mean"], c=c_, marker=m_, s=90, label=name, edgecolors="black", linewidths=0.5, zorder=3)
    axes[1].scatter(row["energy_kwh_mean"], row["peak_kw_mean"], c=c_, marker=m_, s=90, edgecolors="black", linewidths=0.5, zorder=3)
axes[0].set_xlabel("Energy Cost (kWh / episode)"); axes[0].set_ylabel("Comfort Violation")
axes[0].set_title("(a) Energy Cost vs. Comfort Violation"); axes[0].grid(alpha=0.3)
axes[1].set_xlabel("Energy Cost (kWh / episode)"); axes[1].set_ylabel("Peak Demand (kW)")
axes[1].set_title("(b) Energy Cost vs. Peak Demand"); axes[1].grid(alpha=0.3)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results", "fig6_pareto_tradeoff.png"), dpi=200, bbox_inches="tight")
plt.show()
print("Saved Fig. 6")'''))

# ============================================================================
cells.append(md("""## 16. Consolidated Summary

Every number above came from a model trained from scratch in this notebook run,
zero pretrained checkpoints. Values will differ somewhat from the numbers printed
in `iot_IEEE.docx` (normal run-to-run training variance) -- both are real, neither
is fabricated to match the other."""))
cells.append(code('''final_summary = {
    "generated_at": datetime.datetime.now().isoformat(),
    "device": str(DEVICE),
    "provenance": "Fully self-contained, single-notebook run. No external .py files "
                  "imported, no pretrained checkpoints loaded -- every model (3 "
                  "classification baselines + proposed gated classifier, and 6 RL "
                  "configurations for Tables VI/VII) was trained from scratch in this run.",
    "table_i_node_mapping": IHEPC_CHANNEL_MAP,
    "table_v_classification": {
        "Rule-Based": {"accuracy": round(rule_metrics["accuracy"]*100, 2), "mcc": round(rule_metrics["mcc"], 4)},
        "Context-Only MLP": {"accuracy": round(mlp_metrics["accuracy"]*100, 2), "mcc": round(mlp_metrics["mcc"], 4)},
        "Context+GRU (ablation)": {"accuracy": round(gru_metrics["accuracy"]*100, 2), "mcc": round(gru_metrics["mcc"], 4)},
        "Proposed (Gated CGRU+GAT)": {"accuracy": round(proposed_metrics["accuracy"]*100, 2), "mcc": round(proposed_metrics["mcc"], 4),
                                       "n_parameters": n_params_proposed},
    },
    "table_vi_ppo_results": {row["method"]: {"reward": row["reward_mean"], "energy_kwh": row["energy_kwh_mean"],
                                              "comfort_viol": row["comfort_viol_mean"], "peak_kw": row["peak_kw_mean"]}
                              for row in results_table_vi},
    "table_vii_ablation": {row["configuration"]: {"reward": row["reward_mean"], "graph": row["graph"], "hierarchy": row["hierarchy"]}
                            for row in table_vii},
}
with open(os.path.join(OUT_DIR, "results", "final_summary.json"), "w") as f:
    json.dump(final_summary, f, indent=2)
print(json.dumps(final_summary, indent=2))'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 3g written. Total cells:", len(cells))
