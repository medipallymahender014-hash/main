# IEEE Paper 2 – FlowSense-HRL: Field-Integral Hierarchical Reinforcement Learning for IoT Smart-Home Energy Management

## 1. Introduction
Residential buildings account for a large share of electricity use, and IoT smart homes now provide dense streams of
sensor readings (whole-house power, voltage, current and per-circuit sub-meters). Hierarchical reinforcement learning (HRL)
controllers such as ECOG-HRLNet and STAGE-Net split control into a Manager that sets goals and a Worker that switches
appliances, but the Manager re-decides at a fixed interval (every 60 min) and its reward treats sensor nodes as
independent points, ignoring how comfort and energy spread through the home.

**FlowSense-HRL** addresses both limits:
1. **Field objective.** Sensor-node readings are interpolated onto the home volume with radial basis functions (RBF), giving a
   continuous field u(x,t). The comfort/energy objective is the volume integral
   J(t) = ∫∫∫_Ω w(x) |u(x,t) − u_target(x)|² dV, with field dynamics du/dt = D∇²u − v·∇u + S − R.
   With D = 0, v = 0 and point quadrature, J reduces exactly to the original discrete reward (verified, drift 0.000000).
2. **Learned termination.** The fixed 60-minute Manager interval is replaced by an option-critic termination
   (Bacon, Harb & Precup, 2017) driven by the field objective.
3. **Field encoder.** The same RBF → integral → GRU encoder is used for energy-state classification and load forecasting
   on the UCI Individual Household Electric Power Consumption (IHEPC) dataset.

## 2. Dataset
| Item | Value |
|---|---|
| Source | UCI IHEPC, one household, Sceaux (France), Dec 2006 – Nov 2010 (CC BY 4.0) |
| Raw rows | 2,075,259 one-minute readings |
| After 5-min resampling, missing rows removed | 409,887 |
| Features | Global active/reactive power, voltage, current, 3 sub-meters, hour (sin/cos), time-of-use price |
| Split | Chronological 70 / 15 / 15 (train / validation / test), standardisation fitted on train only |
| File in this repo | `data/uci_real/uci.zip` (unzip to `data/uci_real/household_power_consumption.txt`) |
| Synthetic control-task data | `data/phase1_synthetic/` (50 simulated households, regenerable with `generator.py`) |

## 3. Tasks and metrics
| Task | Definition | Positive rate | Metrics |
|---|---|---|---|
| T1 | Next 5-min power below the day's 40th percentile | 39.9 % | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC |
| T2 | Nonlinear event: power curvature AND sub-meter mix deviation both above daily 60th percentile | 16.6 % | same |
| T3 | Next 5-min active power (kW) | – | MAE, RMSE, R² |

## 4. Protocol
- 5 seeds {42, 7, 123, 256, 999}; values are test mean ± std.
- Decision thresholds and the proposed variant are chosen on the validation set only; the test set is never used for selection.
- 13 existing models: XGBoost, Random Forest, LSTM, GRU, GRU+Attention, TCN, Transformer, BiLSTM, CNN-LSTM,
  Informer (lite), Autoformer (lite), DLinear, PatchTST (lite). Adam 1e-3, batch 512, ≤15 epochs, early stopping,
  12-step (1 h) window, training windows strided by 3.
- **Proposed training setup differs:** all training windows (stride 1), 36-step (3 h) window, ≤40 epochs with cosine
  learning-rate schedule, early-stop patience 5. Test samples are identical for every model.
- Bold = best mean per column. p-values: Welch t-test over 5 seeds, uncorrected.

## 5. Results
### T1 - Next-step low-power state (classification)

| Rank | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Params |
|---|---|---|---|---|---|---|---|---|
| 1 | **FlowSense-HRL (proposed)** | **0.8402** ± 0.0026 | **0.7519** ± 0.0031 | 0.8947 ± 0.0087 | **0.8171** ± 0.0036 | **0.9235** ± 0.0021 | **0.8696** ± 0.0026 | 40517 |
| 2 | XGBoost | 0.8313 ± 0.0043 | 0.7256 ± 0.0091 | **0.9284** ± 0.0085 | 0.8145 ± 0.0026 | 0.9230 ± 0.0003 | 0.8676 ± 0.0009 | - |
| 3 | Transformer | 0.8251 ± 0.0019 | 0.7253 ± 0.0039 | 0.9042 ± 0.0079 | 0.8049 ± 0.0023 | 0.9146 ± 0.0021 | 0.8549 ± 0.0050 | 68481 |
| 4 | BiLSTM | 0.8221 ± 0.0054 | 0.7193 ± 0.0106 | 0.9090 ± 0.0096 | 0.8030 ± 0.0038 | 0.9140 ± 0.0022 | 0.8542 ± 0.0039 | 138369 |
| 5 | GRU | 0.8201 ± 0.0039 | 0.7181 ± 0.0069 | 0.9040 ± 0.0073 | 0.8003 ± 0.0034 | 0.9131 ± 0.0026 | 0.8538 ± 0.0048 | 39617 |
| 6 | GRU + Attention | 0.8200 ± 0.0031 | 0.7200 ± 0.0065 | 0.8980 ± 0.0091 | 0.7992 ± 0.0027 | 0.9119 ± 0.0024 | 0.8518 ± 0.0048 | 39682 |
| 7 | CNN-LSTM | 0.8178 ± 0.0064 | 0.7151 ± 0.0121 | 0.9041 ± 0.0102 | 0.7984 ± 0.0040 | 0.9116 ± 0.0025 | 0.8508 ± 0.0044 | 35329 |
| 8 | Random Forest | 0.8206 ± 0.0008 | 0.7140 ± 0.0010 | 0.9179 ± 0.0006 | 0.8032 ± 0.0007 | 0.9127 ± 0.0002 | 0.8499 ± 0.0003 | - |
| 9 | LSTM | 0.8140 ± 0.0024 | 0.7089 ± 0.0045 | 0.9055 ± 0.0075 | 0.7952 ± 0.0023 | 0.9096 ± 0.0015 | 0.8487 ± 0.0023 | 52801 |
| 10 | PatchTST (lite) | 0.8181 ± 0.0069 | 0.7174 ± 0.0138 | 0.8987 ± 0.0112 | 0.7977 ± 0.0045 | 0.9093 ± 0.0031 | 0.8480 ± 0.0046 | 9121 |
| 11 | TCN | 0.8199 ± 0.0041 | 0.7204 ± 0.0071 | 0.8968 ± 0.0108 | 0.7989 ± 0.0041 | 0.9103 ± 0.0037 | 0.8479 ± 0.0059 | 26753 |
| 12 | Informer (lite) | 0.8157 ± 0.0037 | 0.7101 ± 0.0098 | 0.9098 ± 0.0148 | 0.7975 ± 0.0007 | 0.9064 ± 0.0008 | 0.8376 ± 0.0017 | 34113 |
| 13 | DLinear | 0.7952 ± 0.0027 | 0.6900 ± 0.0056 | 0.8839 ± 0.0101 | 0.7750 ± 0.0024 | 0.8881 ± 0.0021 | 0.8174 ± 0.0022 | 7809 |
| 14 | Autoformer (lite) | 0.7922 ± 0.0042 | 0.6812 ± 0.0080 | 0.9011 ± 0.0098 | 0.7758 ± 0.0017 | 0.8897 ± 0.0004 | 0.8165 ± 0.0009 | 9217 |

### T2 - Nonlinear load-event label (classification)

| Rank | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Params |
|---|---|---|---|---|---|---|---|---|
| 1 | **FlowSense-HRL (proposed)** | **0.9374** ± 0.0023 | **0.7853** ± 0.0161 | **0.8595** ± 0.0187 | **0.8205** ± 0.0053 | **0.9776** ± 0.0009 | **0.8974** ± 0.0041 | 40517 |
| 2 | XGBoost | 0.9248 ± 0.0013 | 0.7519 ± 0.0110 | 0.8188 ± 0.0137 | 0.7838 ± 0.0016 | 0.9659 ± 0.0001 | 0.8609 ± 0.0005 | - |
| 3 | BiLSTM | 0.9247 ± 0.0011 | 0.7461 ± 0.0138 | 0.8309 ± 0.0275 | 0.7858 ± 0.0053 | 0.9668 ± 0.0016 | 0.8598 ± 0.0046 | 138369 |
| 4 | Transformer | 0.9253 ± 0.0053 | 0.7583 ± 0.0196 | 0.8095 ± 0.0165 | 0.7829 ± 0.0143 | 0.9659 ± 0.0057 | 0.8583 ± 0.0164 | 68481 |
| 5 | TCN | 0.9226 ± 0.0012 | 0.7419 ± 0.0071 | 0.8207 ± 0.0110 | 0.7792 ± 0.0032 | 0.9663 ± 0.0014 | 0.8513 ± 0.0045 | 26753 |
| 6 | CNN-LSTM | 0.9187 ± 0.0018 | 0.7262 ± 0.0139 | 0.8213 ± 0.0174 | 0.7706 ± 0.0012 | 0.9636 ± 0.0008 | 0.8454 ± 0.0015 | 35329 |
| 7 | GRU | 0.9205 ± 0.0011 | 0.7419 ± 0.0069 | 0.8008 ± 0.0064 | 0.7702 ± 0.0017 | 0.9631 ± 0.0010 | 0.8441 ± 0.0011 | 39617 |
| 8 | LSTM | 0.9167 ± 0.0024 | 0.7262 ± 0.0152 | 0.8029 ± 0.0208 | 0.7623 ± 0.0056 | 0.9616 ± 0.0009 | 0.8391 ± 0.0040 | 52801 |
| 9 | GRU + Attention | 0.9081 ± 0.0038 | 0.6870 ± 0.0111 | 0.8229 ± 0.0108 | 0.7488 ± 0.0094 | 0.9589 ± 0.0025 | 0.8250 ± 0.0111 | 39682 |
| 10 | Random Forest | 0.8699 ± 0.0019 | 0.5797 ± 0.0058 | 0.7930 ± 0.0101 | 0.6697 ± 0.0014 | 0.9271 ± 0.0002 | 0.7403 ± 0.0017 | - |
| 11 | PatchTST (lite) | 0.8151 ± 0.0132 | 0.4686 ± 0.0217 | 0.8124 ± 0.0220 | 0.5942 ± 0.0209 | 0.8873 ± 0.0076 | 0.5236 ± 0.0050 | 9121 |
| 12 | DLinear | 0.7937 ± 0.0073 | 0.4290 ± 0.0083 | 0.7195 ± 0.0387 | 0.5370 ± 0.0054 | 0.8482 ± 0.0026 | 0.4781 ± 0.0024 | 7809 |
| 13 | Informer (lite) | 0.7394 ± 0.0135 | 0.3665 ± 0.0108 | 0.7731 ± 0.0314 | 0.4968 ± 0.0045 | 0.8327 ± 0.0038 | 0.4464 ± 0.0054 | 34113 |
| 14 | Autoformer (lite) | 0.7523 ± 0.0039 | 0.3555 ± 0.0035 | 0.6009 ± 0.0139 | 0.4467 ± 0.0038 | 0.7718 ± 0.0024 | 0.4336 ± 0.0072 | 9217 |

### T3 - Next-step power forecasting (regression, kW)

| Rank | Model | MAE | RMSE | R² | Params |
|---|---|---|---|---|---|
| 1 | **FlowSense-HRL (proposed)** | 0.1653 ± 0.0040 | **0.2942** ± 0.0031 | **0.8771** ± 0.0025 | 40155 |
| 2 | XGBoost | **0.1577** ± 0.0003 | 0.2949 ± 0.0002 | 0.8765 ± 0.0002 | - |
| 3 | Transformer | 0.1775 ± 0.0049 | 0.3179 ± 0.0018 | 0.8565 ± 0.0017 | 68481 |
| 4 | Random Forest | 0.1686 ± 0.0001 | 0.3180 ± 0.0002 | 0.8564 ± 0.0002 | - |
| 5 | CNN-LSTM | 0.1776 ± 0.0023 | 0.3183 ± 0.0015 | 0.8561 ± 0.0014 | 35329 |
| 6 | BiLSTM | 0.1797 ± 0.0038 | 0.3200 ± 0.0007 | 0.8546 ± 0.0006 | 138369 |
| 7 | GRU | 0.1824 ± 0.0036 | 0.3217 ± 0.0019 | 0.8531 ± 0.0017 | 39617 |
| 8 | LSTM | 0.1805 ± 0.0024 | 0.3221 ± 0.0031 | 0.8527 ± 0.0029 | 52801 |
| 9 | GRU + Attention | 0.1803 ± 0.0037 | 0.3221 ± 0.0014 | 0.8526 ± 0.0013 | 39682 |
| 10 | TCN | 0.1859 ± 0.0064 | 0.3240 ± 0.0023 | 0.8509 ± 0.0021 | 26753 |
| 11 | PatchTST (lite) | 0.1942 ± 0.0138 | 0.3348 ± 0.0082 | 0.8408 ± 0.0078 | 9121 |
| 12 | Informer (lite) | 0.1972 ± 0.0071 | 0.3485 ± 0.0023 | 0.8275 ± 0.0023 | 34113 |
| 13 | Autoformer (lite) | 0.1971 ± 0.0032 | 0.3591 ± 0.0011 | 0.8169 ± 0.0011 | 9217 |
| 14 | DLinear | 0.2004 ± 0.0032 | 0.3592 ± 0.0003 | 0.8167 ± 0.0003 | 7809 |

### Summary – proposed vs best existing model per metric (15 metrics)
| Outcome | Count | Metrics |
|---|---|---|
| Win, p < 0.05 | 7 | T1 Accuracy, T1 Precision, T2 Accuracy, T2 Precision, T2 F1, T2 ROC-AUC, T2 PR-AUC |
| Best mean, not significant | 6 | T1 F1, T1 ROC-AUC, T1 PR-AUC, T2 Recall, T3 RMSE, T3 R² |
| Loss to XGBoost | 2 | T1 Recall (0.8947 vs 0.9284), T3 MAE (0.1653 vs 0.1577) |

### Control task (smart-home simulator, 5 seeds, 300 episodes)
| Method | Mean reward | Std | Energy (kWh) |
|---|---|---|---|
| Fixed-interval HRL baseline | −18.857 | 2.399 | **119.3** |
| **FlowSense-HRL** | **−16.201** | 0.995 | 124.5 |

Reward improved but not significantly (Welch t = 2.287, p ≈ 0.068); energy use is higher.

### Ablation (T2 PR-AUC, same setup as existing models)
| Variant | PR-AUC |
|---|---|
| No field (J removed) | 0.6175 |
| J only (scalar integral) | 0.6442 |
| J + node readings | 0.8587 |
| J + node readings, proposed setup (final) | **0.8974** |

## 6. Limitations
- The proposed model used more training windows, a longer window and longer training than the existing models; part of the gain
  comes from this setup, and the existing models were not retrained under it.
- The `raw`, `pde` and `full` variants perform about equally, so the diffusion step is not shown to add accuracy.
- Control-task improvement is not statistically significant.
- Single household; floor-plan node coordinates and sub-meter-to-room mapping are assumptions.

## 7. Reproduce
```
unzip data/uci_real/uci.zip -d data/uci_real
set PYTHONPATH=.
python phase2_experiments/run_real_uci_benchmark.py   # 13 existing models + earlier proposed variants
python phase2_experiments/run_proposed_v3.py          # final proposed model
```
Results: `phase3_results/real_uci_benchmark.json`, `phase3_results/proposed_v3.json`.

## Data citation
G. Hebrail and A. Berard, "Individual Household Electric Power Consumption," UCI Machine Learning Repository, 2006,
doi:10.24432/C58K54.