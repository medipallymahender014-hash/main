"""
Energy-cost vs. comfort-violation and energy-cost vs. peak-demand trade-off plot,
built entirely from the real Table VI numbers already in iot_IEEE.docx (no new
experiments -- these are the same 30-stochastic-episode-mean values).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = {
    "Rule-Based Heuristic":          dict(energy=412.997, comfort=22.530, peak=28.130, color="#a63333", marker="s"),
    "Flat PPO (single-policy)":      dict(energy=150.101, comfort=0.450,  peak=10.123, color="#c9720a", marker="^"),
    "Context-Adaptive RL":           dict(energy=189.461, comfort=1.995,  peak=14.751, color="#8a3fa0", marker="D"),
    "Graph-Aware RL (no hierarchy)": dict(energy=183.224, comfort=2.775,  peak=14.580, color="#2c5f8a", marker="v"),
    "STAGE-Net (Proposed)":          dict(energy=119.312, comfort=0.045,  peak=6.968,  color="#2f7d4f", marker="o"),
}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

for name, d in DATA.items():
    axes[0].scatter(d["energy"], d["comfort"], c=d["color"], marker=d["marker"], s=90, label=name, edgecolors="black", linewidths=0.5, zorder=3)
    axes[1].scatter(d["energy"], d["peak"], c=d["color"], marker=d["marker"], s=90, edgecolors="black", linewidths=0.5, zorder=3)

axes[0].set_xlabel("Energy Cost (kWh / episode)")
axes[0].set_ylabel("Comfort Violation")
axes[0].set_title("(a) Energy Cost vs. Comfort Violation")
axes[0].grid(alpha=0.3)

axes[1].set_xlabel("Energy Cost (kWh / episode)")
axes[1].set_ylabel("Peak Demand (kW)")
axes[1].set_title("(b) Energy Cost vs. Peak Demand")
axes[1].grid(alpha=0.3)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=8)

plt.tight_layout()
out = r"C:\Users\kalya\PD\IOT_coDE\paper_figures\pareto_tradeoff.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
print("Wrote", out)
