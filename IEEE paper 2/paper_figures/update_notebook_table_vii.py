import json
import uuid

NB_PATH = r"C:\Users\kalya\PD\IOT_ipynb_f\ieee_iot\ECOG_HRLNet_IEEE_CONFERENCE.ipynb"


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

cells = nb["cells"]

# Find index of cell 19 (the ablation-loading code cell) to insert right after it
insert_at = None
for i, c in enumerate(cells):
    if c["cell_type"] == "code" and 'ablation_summary.json' in "".join(c["source"]):
        insert_at = i + 1
        break
assert insert_at is not None, "anchor cell not found"

new_md = md("""## 7b. Real Table VII: Graph x Hierarchy Ablation (equal 200-episode budget)

Isolates the individual contributions of the graph-attention layer and the hierarchical
Manager/Worker structure. Three of the four rows come from `results/sci/ablation_summary.json`
(the `full`, `no_graph`, and `no_hierarchy` configurations of the real `ECOGHRLNet` ablation
switch, each trained for 200 episodes). The fourth row -- the flat-policy baseline with no
graph and no hierarchy -- was originally trained for only 150 episodes (a different script,
`training/train_baselines.py`), so it was **retrained for 200 episodes specifically for this
equal-budget comparison** and saved separately to
`results/sci/flat_ppo_200ep_summary.json`, without touching the original checkpoint used for
Table VI's 30-episode stochastic evaluation.""")

new_code = code('''with open("results/sci/flat_ppo_200ep_summary.json") as f:
    flat_ppo_200ep = json.load(f)

table_vii = [
    {"configuration": "Flat PPO (baseline)",          "graph": False, "hierarchy": False,
     "reward_mean": round(flat_ppo_200ep["mean_last20"], 2), "reward_std": round(flat_ppo_200ep["std_last20"], 2)},
    {"configuration": "Graph PPO (no_hierarchy)",      "graph": True,  "hierarchy": False,
     "reward_mean": round(ablation_summary["no_hierarchy"]["mean_last20"], 2), "reward_std": round(ablation_summary["no_hierarchy"]["std_last20"], 2)},
    {"configuration": "Hierarchical PPO (no_graph)",   "graph": False, "hierarchy": True,
     "reward_mean": round(ablation_summary["no_graph"]["mean_last20"], 2), "reward_std": round(ablation_summary["no_graph"]["std_last20"], 2)},
    {"configuration": "STAGE-Net (full, proposed)",    "graph": True,  "hierarchy": True,
     "reward_mean": round(ablation_summary["full"]["mean_last20"], 2), "reward_std": round(ablation_summary["full"]["std_last20"], 2)},
]

print("Table VII -- Graph x Hierarchy Ablation (training reward, mean +/- std, last 20 of 200 episodes):")
for row in table_vii:
    print(f"  {row['configuration']:30s} graph={str(row['graph']):5s} hierarchy={str(row['hierarchy']):5s} "
          f"reward={row['reward_mean']:7.2f} +/- {row['reward_std']:.2f}")

print("\\nUnder this equal budget, Flat PPO converges close to Graph PPO and Hierarchical PPO;")
print("only the full STAGE-Net (graph + hierarchy combined) reaches a substantially higher reward,")
print("indicating the two mechanisms are complementary rather than independently sufficient.")''')

new_md_fig = md("""## 7c. Real Fig. 6: Energy-Cost vs. Comfort / Peak-Demand Trade-off

Built entirely from the real Table VI numbers above (`results_table_vi`) -- no new
experiments, the same 30-stochastic-episode-mean values already computed in Section 6.""")

new_code_fig = code('''import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_colors = {"Rule-Based Heuristic": "#a63333", "Flat PPO (single-policy)": "#c9720a",
           "Context-Adaptive RL": "#8a3fa0", "Graph-Aware RL (no hierarchy)": "#2c5f8a",
           "STAGE-Net (Proposed)": "#2f7d4f"}
_markers = {"Rule-Based Heuristic": "s", "Flat PPO (single-policy)": "^",
            "Context-Adaptive RL": "D", "Graph-Aware RL (no hierarchy)": "v",
            "STAGE-Net (Proposed)": "o"}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for row in results_table_vi:
    name = row["method"]
    c, m = _colors.get(name, "#555555"), _markers.get(name, "o")
    axes[0].scatter(row["energy_kwh_mean"], row["comfort_viol_mean"], c=c, marker=m, s=90,
                     label=name, edgecolors="black", linewidths=0.5, zorder=3)
    axes[1].scatter(row["energy_kwh_mean"], row["peak_kw_mean"], c=c, marker=m, s=90,
                     edgecolors="black", linewidths=0.5, zorder=3)
axes[0].set_xlabel("Energy Cost (kWh / episode)"); axes[0].set_ylabel("Comfort Violation")
axes[0].set_title("(a) Energy Cost vs. Comfort Violation"); axes[0].grid(alpha=0.3)
axes[1].set_xlabel("Energy Cost (kWh / episode)"); axes[1].set_ylabel("Peak Demand (kW)")
axes[1].set_title("(b) Energy Cost vs. Peak Demand"); axes[1].grid(alpha=0.3)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results", "fig6_pareto_tradeoff.png"), dpi=200, bbox_inches="tight")
plt.show()
print("Saved", os.path.join(OUT_DIR, "results", "fig6_pareto_tradeoff.png"))''')

cells[insert_at:insert_at] = [new_md, new_code, new_md_fig, new_code_fig]

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Inserted 4 cells at position", insert_at, "-- total cells now", len(cells))
