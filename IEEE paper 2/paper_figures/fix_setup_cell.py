import json

path = r"C:\Users\kalya\PD\IOT_ipynb_f\ieee_iot\ECOG_HRLNet_IEEE_CONFERENCE.ipynb"
with open(path, encoding="utf-8") as f:
    nb = json.load(f)

new_src = '''import os, sys, json, time, datetime, inspect
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IOT_CODE = r"C:\\Users\\kalya\\PD\\IOT_coDE"
sys.path.insert(0, IOT_CODE)
os.chdir(IOT_CODE)  # several real modules load data/config via relative paths

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
print("Working directory:", os.getcwd())

OUT_DIR = "outputs_ieee_full"
os.makedirs(os.path.join(OUT_DIR, "results"), exist_ok=True)'''

nb["cells"][2]["source"] = new_src.splitlines(keepends=True)
with open(path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(new_src)
