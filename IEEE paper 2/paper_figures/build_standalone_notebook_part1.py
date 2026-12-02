"""
Builds STAGE_Net_Full_Colab.ipynb: ONE fully self-contained notebook.
- No sys.path tricks, no `from models.X import Y` local-module imports.
- Every real class/function is pasted verbatim (or a clearly-labeled faithful
  equivalent where noted) as inline code cells.
- No pretrained checkpoints are loaded anywhere -- every model is trained from
  scratch inside this notebook.
- Only reproduces content that is actually in iot_IEEE.docx: Tables I-VII,
  Figures 3/4/5/6 (Figs 1-2 are hand-drawn architecture/flow diagrams, not
  data-driven, so not regenerated here).
"""
import json
import uuid

NB_PATH = r"C:\Users\kalya\PD\STAGE_Net_Colab\STAGE_Net_Full_Colab.ipynb"


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = []

# ============================================================================
cells.append(md("""# STAGE-Net -- Fully Self-Contained, Train-From-Scratch Notebook

This notebook reproduces every real, data-driven table and figure in
`iot_IEEE.docx` ("STAGE-Net: An Edge-Based Graph Hierarchical Reinforcement
Learning Framework for Smart Home Energy Optimization"), on its own:

- **No external `.py` files are imported.** Every model class (`ContextualInputModule`,
  `GraphAttentionModule`, `HighLevelPolicy`, `LowLevelPolicy`, `ECOGHRLNet`/STAGE-Net,
  `FlatRLPolicy`, `ContextAdaptivePolicy`, `GraphAwarePolicy`, `RuleBasedController`,
  `SmartHomeEnv`, `Appliance`) and every training routine (PPO update, GAE, rollout
  buffers) is pasted directly into a code cell below, verbatim from the real
  production codebase (`IOT_coDE`).
- **No pretrained checkpoints are loaded.** Every model -- the UCI classifier, all 3
  classification baselines, and all 4-6 RL policies -- is trained from scratch inside
  this notebook, in this run.
- **Only one external file is needed**: the preprocessed UCI dataset
  (`data/phase2_hybrid/online_processed/uci_processed.npz`), which must sit next to
  this notebook. That is a *data* cache (raw dataset -> real preprocessing already
  applied), not a trained-model checkpoint, so it is not excluded by rule 4 above.
- **Scope is limited to what the paper actually reports.** Tables I-VII and Figures
  3-6 (Figs. 1-2 are hand-drawn architecture/flow diagrams, not code-generated, so
  they are not reproduced here).

**Runtime warning:** Section 6 trains 6 real RL policies from scratch (200 episodes
each, matching the paper's Table VII budget) -- this is genuinely slow (tens of
minutes to a few hours depending on hardware). There is no shortcut that stays
faithful to "train from scratch, real numbers only."

**Table VI vs. Table VII -- two different sets of models, kept clearly separate:**
- Table VI's 5 methods are: `RuleBasedController` (no training), `FlatRLPolicy`,
  `ContextAdaptivePolicy`, `GraphAwarePolicy` (three separate, simpler baseline
  architectures), and full STAGE-Net -- each evaluated with a 30-episode stochastic
  post-training rollout.
- Table VII's 4 configurations are all **ablations of STAGE-Net itself**
  (`ECOGHRLNet` with its graph-attention layer removed, or its Manager/hierarchy
  disabled, or both present) -- a from-scratch **training-reward** comparison, not
  the same models as Table VI. `FlatRLPolicy` is reused for Table VII's "Flat PPO"
  row since it is genuinely the same (graph=No, hierarchy=No) configuration."""))

# ============================================================================
cells.append(md("## 1. Setup"))
cells.append(code('''!pip install -q gymnasium

import os, json, time, datetime, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import Adam
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

DATA_NPZ = "data/phase2_hybrid/online_processed/uci_processed.npz"
assert os.path.exists(DATA_NPZ), (
    f"Dataset not found at {DATA_NPZ} -- make sure the data/ folder sits next to "
    "this notebook (Files pane, top-level, same directory).")

OUT_DIR = "outputs_stage_net"
os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)
print("Setup complete.")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump({"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5}, f, indent=1)
print("Part 1 written:", len(cells), "cells")
