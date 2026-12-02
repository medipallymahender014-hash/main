"""Experimental workflow diagram -- distinct from fig_architecture.png (which
shows the MODEL architecture). This one shows the real experiment PIPELINE:
data -> environment/dataset prep -> training loop -> evaluation -> the
statistical decision gate, across the 3 tasks (control, classification,
forecasting). Real stages only, matches IMPLEMENTATION_PLAN.md phases."""
import os
import graphviz

os.environ["PATH"] = r"C:\Program Files\Graphviz\bin" + os.pathsep + os.environ.get("PATH", "")
OUT_DIR = r"C:\Users\kalya\PD\IEEE_2_IOT_mahender\phase4_paper"
FONT = "Segoe UI"

# Black-and-white only, per standing preference (memory:
# feedback-architecture-diagram-simple-style, 2026-11-15 update): white
# fill, black border/text throughout; the decision-gate node gets a bolder
# black border instead of a color fill to mark it as the key checkpoint.
STAGE = {"style": "filled,rounded", "shape": "box", "fillcolor": "white", "color": "black", "fontname": FONT, "fontsize": "14"}
TRAIN = {"style": "filled,rounded", "shape": "box", "fillcolor": "white", "color": "black", "fontname": FONT, "fontsize": "14"}
EVAL = {"style": "filled,rounded", "shape": "box", "fillcolor": "white", "color": "black", "fontname": FONT, "fontsize": "14"}
GATE = {"style": "filled,rounded", "shape": "box", "fillcolor": "white", "color": "black", "fontname": FONT, "fontsize": "14", "fontweight": "bold", "penwidth": "2.5"}

g = graphviz.Digraph("flowsense_workflow", format="png")
g.attr(rankdir="TB", fontsize="18", fontname=FONT, nodesep="0.3", ranksep="0.35",
       bgcolor="white", splines="ortho", size="12,16", ratio="compress", center="true",
       dpi="600")
g.attr("node", fontname=FONT, fontsize="14", margin="0.15,0.10", color="black")
g.attr("edge", fontname=FONT, fontsize="11", color="black", penwidth="1.3")

g.node("data", "Real Data Sources\nSmartHomeEnv (16 appliances, 5 rooms)\n+ UCI IHEPC (5-min resampled)", **STAGE)
g.node("split", "Chronological 70/15/15\nTrain / Val / Test Split", **STAGE)

with g.subgraph(name="cluster_train") as c:
    c.attr(label="Training (5 real seeds: 42, 7, 123, 256, 999)", fontsize="13", fontname=FONT, style="dashed", color="#999999")
    c.node("ctrl_train", "Control: 300-episode PPO\n(Manager/Worker + learned termination)", **TRAIN)
    c.node("cls_train", "Classification: 15-epoch\nFlowSenseEncoder + GRU head", **TRAIN)
    c.node("fc_train", "Forecasting: 15-epoch\nFlowSenseEncoder + GRU head", **TRAIN)

g.edge("data", "split")
g.edge("split", "ctrl_train")
g.edge("split", "cls_train")
g.edge("split", "fc_train")

with g.subgraph(name="cluster_eval") as c:
    c.attr(label="Evaluation", fontsize="13", fontname=FONT, style="dashed", color="#999999")
    c.node("ctrl_eval", "Mean reward / energy / comfort\n(last-20-episode window)", **EVAL)
    c.node("cls_eval", "Accuracy / Precision / Recall / F1", **EVAL)
    c.node("fc_eval", "MAE / RMSE / MAPE", **EVAL)

g.edge("ctrl_train", "ctrl_eval")
g.edge("cls_train", "cls_eval")
g.edge("fc_train", "fc_eval")

g.node("gate", "Pre-Declared Decision Gate\nWelch's t-test vs. baseline, \u03b1 = 0.05\n(control task only)", **GATE)
g.node("report", "Honest Reporting\n(wins, losses, and non-significant\nresults all disclosed)", **GATE)

g.edge("ctrl_eval", "gate")
g.edge("gate", "report")
g.edge("cls_eval", "report")
g.edge("fc_eval", "report")

g.render(os.path.join(OUT_DIR, "fig_workflow"), cleanup=True)
print("Wrote", os.path.join(OUT_DIR, "fig_workflow.png"))
