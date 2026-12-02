"""
ECOG-HRLNet architecture diagram — redrawn to match the actual implemented
code (models/ecog_hrlnet.py, run_ieee_uci_eval.py), not the paper's prose.

Real, verified structure:
  Contextual Input Module: LayerNorm -> Linear(64)+ELU -> GRU(2 layers,
  hidden=128) -> Linear(128)                                  [contextual_input.py]
  Graph Intelligence Layer: 7 UCI-backed + 9 proxy load-group nodes (16 total)
  -> GATConv(4 heads, concat) -> GATConv(4 heads, mean) -> mean-pool (64-d)
                                                              [graph_attention.py]
  Two DIFFERENT fusion/heads share this backbone, confirmed by reading both
  scripts end to end (they are not the same code path):
    Path A - UCI classification benchmark (run_ieee_uci_eval.py):
      gated-residual fusion: g = sigmoid(Linear(concat(ctx,graph)));
      fused = ctx + g * Linear_proj(graph)   [gate bias init -2.0, ~0.12 open]
      -> MLP(128->96->2) head -> binary label
    Path B - Hierarchical PPO policy (models/ecog_hrlnet.py encode_state):
      plain concatenation: state = [ctx_emb(128) ; graph_emb(64)] = 192-d
      -> Manager (High-Level Policy, MLP [128,64] -> 27 actions)
      -> action embedding (32-d) concatenated onto state
      -> Worker (Low-Level Policy, MLP [128,64] -> 16 appliances x 3 actions)
No sigmoid gate exists in the PPO path in the current code - do not draw one there.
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

g = graphviz.Digraph("ecog_hrlnet_architecture", format="png")
g.attr(rankdir="TB", fontsize="18", fontname=FONT, nodesep="0.25", ranksep="0.34",
       bgcolor="white", splines="spline", size="15,24", ratio="compress", center="true")
g.attr("node", fontname=FONT, fontsize="14", margin="0.15,0.10")
g.attr("edge", fontname=FONT, fontsize="11", color="#555555", penwidth="1.3")

# ---- Raw context features ----
with g.subgraph(name="cluster_input") as c:
    c.attr(label="Raw Contextual Features (60-step / 5-hour window, F=11)", fontsize="13",
           fontname=FONT, style="dashed", color="#999999")
    c.attr(rank="same")
    c.node("in_occ",   "Power-Derived\nOccupancy Proxy", **INPUT)
    c.node("in_time",  "Cyclical Time-of-Day /\nDay-of-Week Encoding", **INPUT)
    c.node("in_price", "Synthetic TOU\nPrice Proxy", **INPUT)
    c.node("in_hist",  "Historical\nEnergy Rate", **INPUT)

with g.subgraph(name="cluster_graph_input") as c:
    c.attr(label="Device-Interaction Graph (16 appliance nodes)", fontsize="13",
           fontname=FONT, style="dashed", color="#999999")
    c.attr(rank="same")
    c.node("in_real_nodes", "7 UCI Sub-Metering-Backed\nLoad-Group Nodes", **INPUT)
    c.node("in_proxy_nodes", "9 Global-Power\nProxy Nodes", **INPUT)
    c.node("in_edges", "Fully-Connected\nEdges (co-usage)", **INPUT)

# ---- Encoders (shared backbone) ----
g.node("ctx_enc", "Contextual Input Module\nLayerNorm -> Linear(64)+ELU -> GRU (2 layers, h=128) -> Linear(128)",
       **ENCODER)
g.node("gat_enc", "Graph Intelligence Layer\nGATConv (4 heads, concat) -> GATConv (4 heads, mean) -> mean-pool (64-d)",
       **ENCODER)

g.edge("in_occ", "ctx_enc"); g.edge("in_time", "ctx_enc")
g.edge("in_price", "ctx_enc"); g.edge("in_hist", "ctx_enc")
g.edge("in_real_nodes", "gat_enc"); g.edge("in_proxy_nodes", "gat_enc"); g.edge("in_edges", "gat_enc")

# ---- Path A: classification benchmark (gated-residual fusion) ----
with g.subgraph(name="cluster_pathA") as c:
    c.attr(label="Path A \u2014 UCI Classification Benchmark (run_ieee_uci_eval.py)",
           fontsize="13", fontname=FONT, style="dashed", color="#999999")
    c.node("gate", "Proposed: STAGE-Net Gated-Residual Fusion\nLearned sigmoid gate blends the graph embedding into the context embedding\nGate starts nearly closed (context-only) and opens during training", **FUSION)
    c.node("cls_head", "Classification Head\nLinear(128\u219296)+ReLU+Dropout \u2192 Linear(96\u21922)", **OUT)
    c.node("cls_out", "Binary Label:\nnext-interval power \u2265 rolling 40th pct.", **OUT)

g.edge("ctx_enc", "gate")
g.edge("gat_enc", "gate")
g.edge("gate", "cls_head")
g.edge("cls_head", "cls_out")

# ---- Path B: hierarchical PPO policy (plain concatenation) ----
with g.subgraph(name="cluster_pathB") as c:
    c.attr(label="Path B \u2014 Hierarchical PPO Policy (models/ecog_hrlnet.py)",
           fontsize="13", fontname=FONT, style="dashed", color="#999999")
    c.node("concat", "State Concatenation\nContext embedding and graph embedding joined side by side (192 dimensions total)\nNo gate on this path", **FUSION)
    c.node("manager", "Manager \u2014 High-Level Policy\nMLP [128,64] \u2192 27 actions (hourly, budget\u00d7mode\u00d7priority)", **OUT)
    c.node("action_emb", "High-Level Action\nEmbedding (32-d)", **AUX)
    c.node("worker", "Worker \u2014 Low-Level Policy\nMLP [128,64] \u2192 16 appliances \u00d7 3 actions (5-min)", **OUT)

g.edge("ctx_enc", "concat")
g.edge("gat_enc", "concat")
g.edge("concat", "manager")
g.edge("manager", "action_emb", style="dashed", label="embed high-level action")
g.edge("action_emb", "worker", style="dashed")
g.edge("concat", "worker")

# ---- Edge deployment footnote ----
g.node("edge_note", "Edge Inference: 0.71M-1.28M params (config-dependent), 14.7 ms avg. CPU latency\n(structurally compatible with federated deployment \u2014 not experimentally validated)",
       **AUX)
g.edge("cls_out", "edge_note", style="invis")
g.edge("worker", "edge_note", style="invis")

# ---- Legend ----
with g.subgraph(name="cluster_legend") as c:
    c.attr(label="Legend", fontsize="12", fontname=FONT, style="dashed", color="#999999")
    c.node("leg_input", "Raw input", **{**INPUT, "fontsize": "11"})
    c.node("leg_enc", "Shared encoder", **{**ENCODER, "fontsize": "11"})
    c.node("leg_fusion", "Fusion (differs by path)", **{**FUSION, "fontsize": "11", "fontweight": "normal"})
    c.node("leg_aux", "Embedding / auxiliary", **{**AUX, "fontsize": "11"})
    c.node("leg_out", "Head / output", **{**OUT, "fontsize": "11"})
    c.attr(rank="same")

g.edge("edge_note", "leg_input", style="invis")

g.render(os.path.join(OUT_DIR, "ecog_hrlnet_architecture"), cleanup=True)
print("Wrote", os.path.join(OUT_DIR, "ecog_hrlnet_architecture.png"))
