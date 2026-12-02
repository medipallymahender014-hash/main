"""Simple IEEE-style FlowSense-HRL architecture diagram: short-word labels,
top-to-bottom flow, rounded pastel boxes, no paragraphs/equations -- the
same proven style as fig_architecture.png in phase4_paper, just built for
this image's content (Option-Critic, Manager/Worker PPO made explicit as
separate boxes, matching the reference the user provided)."""
import os
import graphviz

os.environ["PATH"] = r"C:\Program Files\Graphviz\bin" + os.pathsep + os.environ.get("PATH", "")
OUT_DIR = r"C:\Users\kalya\PD\IEEE_2_IOT_mahender\paper_figures"
FONT = "Segoe UI"

# Black-and-white only, per standing preference (see memory:
# feedback-architecture-diagram-simple-style, 2026-11-15 update): white
# fill, black border/text throughout; proposed/novel components get a
# bolder black border instead of a color fill.
BW = {"style": "filled,rounded", "shape": "box", "fillcolor": "white", "color": "black", "fontname": FONT, "fontsize": "13"}
BW_BOLD = {"style": "filled,rounded", "shape": "box", "fillcolor": "white", "color": "black", "fontname": FONT, "fontsize": "13", "fontweight": "bold", "penwidth": "2.5"}
INPUT = BW
FIELD = BW
ENC = BW_BOLD
NOVEL = BW_BOLD
OUT = BW

g = graphviz.Digraph("flowsense_simple", format="png")
g.attr(rankdir="TB", fontname=FONT, nodesep="0.3", ranksep="0.4",
       bgcolor="white", splines="ortho", size="10,14", ratio="compress", center="true",
       label="Proposed FlowSense-HRL Architecture", labelloc="t", fontsize="18",
       dpi="600")
g.attr("node", fontname=FONT, fontsize="13", margin="0.15,0.10", color="black")
g.attr("edge", fontname=FONT, fontsize="10", color="black", penwidth="1.3")

g.node("in", "Smart-Home Inputs\nEnergy graph + submeters", **INPUT)
g.node("field", "Physics-Informed Field\nRBF + PDE -> J(t)", **FIELD)
g.node("enc", "FlowSense Encoder\n2-layer GRU, state z(t)", **ENC)
g.node("oc", "Option-Critic\nLearns termination \u03b2", **NOVEL)
g.node("mgr", "Manager PPO\nSelects energy option", **ENC)
g.node("wkr", "Worker PPO\nAppliance-level actions", **ENC)
g.node("cls", "Energy-State\nClassification", **OUT)
g.node("fc", "Active-Power\nForecast", **OUT)
g.node("ctrl", "Smart-Home Control\nScheduling, comfort", **OUT)
g.node("rwd", "Energy + Comfort\nReward", **OUT)

g.edge("in", "field")
g.edge("in", "enc", label="context")
g.edge("field", "enc", label="field")
g.edge("field", "oc", label="\u0394J")
g.edge("enc", "oc", label="z(t)")
g.edge("enc", "mgr", label="z(t)")
g.edge("enc", "wkr", label="z(t)")
g.edge("enc", "cls")
g.edge("enc", "fc")
g.edge("oc", "mgr", label="new option")
g.edge("oc", "wkr", label="continue")
g.edge("mgr", "wkr", label="option")
g.edge("wkr", "ctrl")
g.edge("ctrl", "rwd")
g.edge("rwd", "oc", label="update", style="dashed")
g.edge("rwd", "mgr", label="update", style="dashed")
g.edge("rwd", "wkr", label="update", style="dashed")

g.render(os.path.join(OUT_DIR, "flowsense_simple"), cleanup=True)
print("Wrote", os.path.join(OUT_DIR, "flowsense_simple.png"))
