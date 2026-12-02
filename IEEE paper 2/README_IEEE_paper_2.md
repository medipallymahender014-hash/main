# IEEE Paper 2 – FlowSense-HRL (code and results)

## Data
Raw data is not included. Download the UCI "Individual household electric power consumption" dataset
and place `household_power_consumption.txt` in `data/uci_real/`.

## Main scripts
- `phase2_experiments/run_real_uci_benchmark.py` – 17 models x 3 tasks x 5 seeds (results: `phase3_results/real_uci_benchmark.json`)
- `phase2_experiments/run_proposed_v3.py` – improved proposed model (results: `phase3_results/proposed_v3.json`)
- `phase4_paper/apply_real_uci_update.py` – updates the paper tables

## Run
```
set PYTHONPATH=.
python phase2_experiments/run_real_uci_benchmark.py
python phase2_experiments/run_proposed_v3.py
```

Note: the proposed v3 run uses all training windows, a 36-step lookback and up to 40 epochs;
the existing models use stride-3 training windows, a 12-step lookback and up to 15 epochs.
The test samples are identical for all models.
