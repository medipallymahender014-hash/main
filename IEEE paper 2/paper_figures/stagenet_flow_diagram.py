"""
STAGE-Net implementation flow diagram (Figure 2) -- corrected to match the real
two-path pipeline established in Figure 1: the old diagram showed one linear
flow that conflated the UCI classification benchmark with the hierarchical PPO
policy as if they were one sequential pipeline. They are two independent real
pipelines sharing only the two encoders (Contextual GRU, Graph Attention).
"""
import os
import graphviz

os.environ["PATH"] = r"C:\Users\kalya\anaconda3\Library\bin" + os.pathsep + os.environ.get("PATH", "")

OUT_DIR = r"C:\Users\kalya\PD\IOT_coDE\paper_figures"
FONT = "Segoe UI"

INPUT   = {"style": "filled,rounded", "shape": "box", "fillcolor": "#eef2f7", "color": "#5b6b7f", "fontname": FONT, "fontsize": "14"}
PRE     = {"style": "filled,rounded", "shape": "box", "fillcolor": "#dbe9f7", "color": "#2c5f8a", "fontname": FONT, "fontsize": "14"}
ENCODER = {"style": "filled,rounded", "shape": "box", "fillcolor": "#dff3e3", "color": "#2f7d4f", "fontname": FONT, "fontsize": "14"}
FUSION  = {"style": "filled,rounded", "shape": "box", "fillcolor": "#fde6cc", "color": "#c9720a", "fontname": FONT, "fontsize": "15", "fontweight": "bold", "penwidth": "2"}
AUX     = {"style": "filled,rounded,dashed", "shape": "box", "fillcolor": "#f6e6f7", "color": "#8a3fa0", "fontname": FONT, "fontsize": "13"}
OUT     = {"style": "filled,rounded", "shape": "box", "fillcolor": "#fbe0e0", "color": "#a63333", "fontname": FONT, "fontsize": "14"}

g = graphviz.Digraph("stagenet_flow", format="png")
g.attr(rankdir="TB", fontsize="18", fontname=FONT, nodesep="0.28", ranksep="0.34",
       bgcolor="white", splines="spline", size="12,20", ratio="compress", center="true")
g.attr("node", fontname=FONT, fontsize="14", margin="0.15,0.10")
g.attr("edge", fontname=FONT, fontsize="11", color="#555555", penwidth="1.3")

g.node("collect", "Collect IoT Power / Sub-Metering Data\n(+ time-of-day, TOU price proxies)", **INPUT)
g.node("prep", "Preprocess & Normalize\n(train-split-only statistics, chronological)", **PRE)
g.node("graph_build", "Construct 7-Node Electrical Load-Group Graph\n(UCI sub-metering -> node mapping, fully-connected edges)", **PRE)

g.node("ctx_enc", "Contextual GRU Encoding\n(60-step / 5-hour history window)", **ENCODER)
g.node("gat_enc", "Graph Attention Encoding\n(learn load-group importance)", **ENCODER)

g.edge("collect", "prep")
g.edge("prep", "graph_build")
g.edge("prep", "ctx_enc")
g.edge("graph_build", "gat_enc")

with g.subgraph(name="cluster_pathA") as c:
    c.attr(label="Path A -- UCI Classification Benchmark", fontsize="13", fontname=FONT,
           style="dashed", color="#999999")
    c.node("gate", "Gated-Residual Fusion\n(learnable sigmoid gate, init near-zero)", **FUSION)
    c.node("cls_head", "Classification Head\n(energy-inefficient state, binary)", **OUT)
    c.node("cls_eval", "Evaluate on Held-Out\nChronological Test Set", **OUT)

with g.subgraph(name="cluster_pathB") as c:
    c.attr(label="Path B -- STAGE-Net Hierarchical PPO Policy (Proposed)", fontsize="13", fontname=FONT,
           style="dashed", color="#999999")
    c.node("concat", "State Concatenation\n(no gate -- context and graph embeddings joined side by side)", **FUSION)
    c.node("manager", "Manager (High-Level Policy)\nstrategic action, every 60 min", **OUT)
    c.node("worker", "Worker (Low-Level Policy)\nper-appliance ON/OFF/LOW, every 5 min", **OUT)
    c.node("apply", "Apply Actions in SmartHomeEnv\n(synthetic simulation)", **OUT)
    c.node("observe", "Observe Reward, Energy,\nComfort, Peak Demand", **OUT)
    c.node("ppo_update", "PPO Update\n(clipped surrogate + GAE, separate optimizers)", **AUX)

g.edge("ctx_enc", "gate"); g.edge("gat_enc", "gate")
g.edge("gate", "cls_head"); g.edge("cls_head", "cls_eval")

g.edge("ctx_enc", "concat"); g.edge("gat_enc", "concat")
g.edge("concat", "manager"); g.edge("manager", "worker", label="action embed")
g.edge("worker", "apply"); g.edge("apply", "observe")
g.edge("observe", "ppo_update"); g.edge("ppo_update", "manager", style="dashed", label="policy update")
g.edge("ppo_update", "worker", style="dashed")

g.node("edge_deploy", "Edge-Side Inference Deployment\n(structurally compatible with federated deployment -- not experimentally validated)",
       **AUX)
g.edge("cls_eval", "edge_deploy", style="invis")
g.edge("observe", "edge_deploy", style="invis")

with g.subgraph(name="cluster_legend") as c:
    c.attr(label="Legend", fontsize="12", fontname=FONT, style="dashed", color="#999999")
    c.node("leg_input", "Raw input", **{**INPUT, "fontsize": "11"})
    c.node("leg_enc", "Shared encoder", **{**ENCODER, "fontsize": "11"})
    c.node("leg_fusion", "Fusion (differs by path)", **{**FUSION, "fontsize": "11", "fontweight": "normal"})
    c.node("leg_aux", "Training-time / feedback", **{**AUX, "fontsize": "11"})
    c.node("leg_out", "Output / evaluation", **{**OUT, "fontsize": "11"})
    c.attr(rank="same")

g.edge("edge_deploy", "leg_input", style="invis")

g.render(os.path.join(OUT_DIR, "stagenet_flow_diagram"), cleanup=True)
print("Wrote", os.path.join(OUT_DIR, "stagenet_flow_diagram.png"))
