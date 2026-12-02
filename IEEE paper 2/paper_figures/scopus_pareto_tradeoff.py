"""
Real energy-cost vs. comfort-violation and energy-cost vs. peak-demand trade-off
plot for the Scopus/journal ECOG-HRLNet paper, built from the real, already-
computed 30-stochastic-episode evaluation (results/sci/real_energy_eval.json) --
no new experiments, same checkpoints already cited by this paper's Table 11.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open(r"C:\Users\kalya\PD\IOT_coDE\results\sci\real_energy_eval.json") as f:
    data = json.load(f)

COLORS = {
    "Rule-Based Heuristic": "#a63333",
    "Flat PPO (single-policy RL)": "#c9720a",
    "Context-Adaptive RL": "#8a3fa0",
    "Graph-Aware RL (no hierarchy)": "#2c5f8a",
    "ECOG-HRLNet (Proposed HRL)": "#2f7d4f",
}
MARKERS = {
    "Rule-Based Heuristic": "s",
    "Flat PPO (single-policy RL)": "^",
    "Context-Adaptive RL": "D",
    "Graph-Aware RL (no hierarchy)": "v",
    "ECOG-HRLNet (Proposed HRL)": "o",
}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for row in data:
    name = row["method"]
    c, m = COLORS[name], MARKERS[name]
    axes[0].scatter(row["energy_kwh_mean"], row["comfort_viol_mean"], c=c, marker=m, s=90,
                     label=name, edgecolors="black", linewidths=0.5, zorder=3)
    axes[1].scatter(row["energy_kwh_mean"], row["peak_kw_mean"], c=c, marker=m, s=90,
                     edgecolors="black", linewidths=0.5, zorder=3)

axes[0].set_xlabel("Energy Consumption (kWh / episode)")
axes[0].set_ylabel("Comfort Violation")
axes[0].set_title("(a) Energy vs. Comfort Violation")
axes[0].grid(alpha=0.3)

axes[1].set_xlabel("Energy Consumption (kWh / episode)")
axes[1].set_ylabel("Peak Demand (kW)")
axes[1].set_title("(b) Energy vs. Peak Demand")
axes[1].grid(alpha=0.3)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=8)
plt.tight_layout()
out = r"C:\Users\kalya\PD\IOT_coDE\paper_figures\scopus_fig14_pareto.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
print("Wrote", out)
