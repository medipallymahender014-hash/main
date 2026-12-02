"""Fig. 1 architecture diagram for the FlowSense-HRL IEEE paper.

Rebuilt to match the user-approved reference structure/style
(C:\\Users\\kalya\\PD\\IEEE_2_IOT_mahender\\paper_figures\\flowsense_simple.png,
make_flowsense_simple.py): plain rounded black-on-white boxes, top-to-bottom
flow, short 2-4 word lines, NO dashed clusters and NO separate legend box.
Novelty is marked directly on the node itself (bolder border + an explicit
"(novel)" tag in the label), not via an external legend -- a reader must be
able to tell what's new from the figure alone.
"""
import os
import graphviz

os.environ["PATH"] = r"C:\Program Files\Graphviz\bin" + os.pathsep + os.environ.get("PATH", "")
OUT_DIR = r"C:\Users\kalya\PD\IEEE_2_IOT_mahender\phase4_paper"
FONT = "Segoe UI"

PLAIN = {"style": "filled,rounded", "shape": "box", "fillcolor": "white", "color": "black", "fontname": FONT, "fontsize": "14"}
NOVEL = {"style": "filled,rounded", "shape": "box", "fillcolor": "white", "color": "black", "fontname": FONT, "fontsize": "14", "fontweight": "bold", "penwidth": "3"}

g = graphviz.Digraph("flowsense_hrl_fig1", format="png")
g.attr(rankdir="TB", fontname=FONT, nodesep="0.3", ranksep="0.4",
       bgcolor="white", splines="ortho", size="9,15", ratio="compress", center="true",
       label="Proposed FlowSense-HRL Architecture", labelloc="t", fontsize="18",
       dpi="600")
g.attr("node", fontname=FONT, fontsize="14", margin="0.15,0.10", color="black")
g.attr("edge", fontname=FONT, fontsize="10", color="black", penwidth="1.3")

g.node("in1", "SmartHomeEnv Graph\n16 appliances, 5 rooms, 1 user", **PLAIN)
g.node("in2", "UCI IHEPC Submeters\nKitchen, laundry, water-heater+AC", **PLAIN)

g.node("rbf", "RBF Field Interpolation\n(existing mechanism)", **PLAIN)
g.node("pde", "Diffusion-Advection PDE\ndu/dt = D\u2207\u00b2u \u2212 v\u00b7\u2207u + S \u2212 R", **PLAIN)
g.node("J", "Triple-Integral Objective J(t)\n(NOVEL)", **NOVEL)

g.node("djdt", "dJ/dt, EMA-smoothed\n(NOVEL)", **NOVEL)
g.node("term", "Learned Termination \u03b2\u03b8(s)\nOption-Critic (NOVEL)\nreplaces fixed 60-min clock", **NOVEL)
g.node("hrl", "Manager/Worker PPO\nGAT + GRU (existing backbone)", **PLAIN)
g.node("rwd", "Energy + Comfort Reward", **PLAIN)

g.node("enc", "FlowSenseEncoder\nJ(t) + context -> 2-layer GRU", **PLAIN)
g.node("cls", "Energy-State\nClassification Head", **PLAIN)
g.node("fc", "Active-Power\nForecasting Head", **PLAIN)

g.edge("in1", "rbf")
g.edge("in2", "rbf")
g.edge("rbf", "pde")
g.edge("pde", "J")

g.edge("J", "djdt")
g.edge("djdt", "term")
g.edge("term", "hrl")
g.edge("hrl", "rwd")
g.edge("rwd", "term", label="policy update", style="dashed")

g.edge("J", "enc")
g.edge("enc", "cls")
g.edge("enc", "fc")

g.render(os.path.join(OUT_DIR, "fig_architecture"), cleanup=True)
print("Wrote", os.path.join(OUT_DIR, "fig_architecture.png"))
