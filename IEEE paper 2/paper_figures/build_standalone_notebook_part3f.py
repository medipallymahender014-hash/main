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
cells.append(md("### 12.1 Flat PPO (graph=No, hierarchy=No) -- feeds Table VI and Table VII"))
cells.append(code('''print("=== Training Flat PPO ===")
flat_model, flat_rewards = train_flat_policy("flat_ppo", seed=CFG_SCI["training"]["seed"])
training_reward_curves["Flat PPO"] = flat_rewards
print(f"Flat PPO: last-20 training reward = {flat_rewards[-20:].mean():.3f} +/- {flat_rewards[-20:].std():.3f}")'''))

cells.append(md("### 12.2 Context-Adaptive RL (graph=No, hierarchy=No, richer context) -- Table VI only"))
cells.append(code('''print("=== Training Context-Adaptive RL ===")
ctx_model, ctx_rewards = train_context_adaptive("context_adaptive", seed=CFG_SCI["training"]["seed"])
training_reward_curves["Context-Adaptive RL"] = ctx_rewards
print(f"Context-Adaptive RL: last-20 training reward = {ctx_rewards[-20:].mean():.3f} +/- {ctx_rewards[-20:].std():.3f}")'''))

cells.append(md("### 12.3 Graph-Aware RL (graph=Yes, hierarchy=No) -- Table VI only "
                 "(distinct from Table VII's 'Graph PPO' -- see banner note above)"))
cells.append(code('''print("=== Training Graph-Aware RL ===")
graph_model, graph_rewards = train_graph_aware("graph_aware", seed=CFG_SCI["training"]["seed"])
training_reward_curves["Graph-Aware RL"] = graph_rewards
print(f"Graph-Aware RL: last-20 training reward = {graph_rewards[-20:].mean():.3f} +/- {graph_rewards[-20:].std():.3f}")'''))

cells.append(md("### 12.4 STAGE-Net, full (graph=Yes, hierarchy=Yes) -- Table VI and Table VII"))
cells.append(code('''print("=== Training STAGE-Net (full) ===")
stage_model, stage_rewards = train_ecog("stage_net_full", seed=CFG_SCI["training"]["seed"], ablation="full", freeze_manager=False)
training_reward_curves["STAGE-Net (full)"] = stage_rewards
print(f"STAGE-Net (full): last-20 training reward = {stage_rewards[-20:].mean():.3f} +/- {stage_rewards[-20:].std():.3f}")'''))

cells.append(md("### 12.5 Hierarchical PPO (graph=No, hierarchy=Yes) -- Table VII only "
                 "(`ECOGHRLNet(ablation=\"no_graph\")`, real supported ablation mode)"))
cells.append(code('''print("=== Training Hierarchical PPO (no_graph ablation) ===")
hier_model, hier_rewards = train_ecog("hierarchical_ppo_no_graph", seed=CFG_SCI["training"]["seed"], ablation="no_graph", freeze_manager=False)
training_reward_curves["Hierarchical PPO (no_graph)"] = hier_rewards
print(f"Hierarchical PPO: last-20 training reward = {hier_rewards[-20:].mean():.3f} +/- {hier_rewards[-20:].std():.3f}")'''))

cells.append(md("### 12.6 Graph PPO (graph=Yes, hierarchy=No) -- Table VII only "
                 "(STAGE-Net's real graph attention, Manager bypassed / fixed action)"))
cells.append(code('''print("=== Training Graph PPO (Manager bypassed) ===")
gppo_model, gppo_rewards = train_ecog("graph_ppo_no_hierarchy", seed=CFG_SCI["training"]["seed"], ablation="full", freeze_manager=True)
training_reward_curves["Graph PPO (no_hierarchy)"] = gppo_rewards
print(f"Graph PPO: last-20 training reward = {gppo_rewards[-20:].mean():.3f} +/- {gppo_rewards[-20:].std():.3f}")'''))

# ============================================================================
cells.append(md("## 13. Table VII -- Graph x Hierarchy Ablation (real, this run, equal 200-episode budget)"))
cells.append(code('''table_vii = [
    {"configuration": "Flat PPO (baseline)",         "graph": False, "hierarchy": False, "curve": "Flat PPO"},
    {"configuration": "Graph PPO (no_hierarchy)",     "graph": True,  "hierarchy": False, "curve": "Graph PPO (no_hierarchy)"},
    {"configuration": "Hierarchical PPO (no_graph)",  "graph": False, "hierarchy": True,  "curve": "Hierarchical PPO (no_graph)"},
    {"configuration": "STAGE-Net (full, proposed)",   "graph": True,  "hierarchy": True,  "curve": "STAGE-Net (full)"},
]
print("Table VII (this run, real, equal 200-episode training budget):")
for row in table_vii:
    r = training_reward_curves[row["curve"]][-20:]
    row["reward_mean"] = round(float(r.mean()), 2); row["reward_std"] = round(float(r.std()), 2)
    print(f"  {row[\'configuration\']:30s} graph={str(row[\'graph\']):5s} hierarchy={str(row[\'hierarchy\']):5s} "
          f"reward={row[\'reward_mean\']:7.2f} +/- {row[\'reward_std\']:.2f}")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 3f written. Total cells:", len(cells))
