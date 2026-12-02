"""
Real rerun for Review Problem 6 (CASES-specific embedded evaluation).

No dedicated embedded/edge device is available in this environment. These
measurements are taken on a local CPU development machine instead, and must be
labeled as such (not as an edge-device benchmark) in the paper. CPU is forced
explicitly (even though this machine also has a CUDA GPU) because an embedded-
deployment latency/memory claim should reflect CPU-only inference, matching
typical microcontroller/edge-CPU deployment, not GPU numbers.
"""
import json
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # force CPU
import numpy as np
import torch
import yaml
import psutil

from models.ecog_hrlnet import ECOGHRLNet
from models.flowsense_field import OptionCriticManager
from environment.smart_home_env import SmartHomeEnv

torch.set_num_threads(os.cpu_count() or 1)

with open("config/config_sci.yaml") as f:
    cfg = yaml.safe_load(f)

device = torch.device("cpu")
model = ECOGHRLNet(cfg).to(device)
model.eval()
mgr = OptionCriticManager(state_dim=cfg["model"]["context_output_dim"] + cfg["model"]["gat_output_dim"]).to(device)
mgr.eval()

_env = SmartHomeEnv(cfg, rng_seed=42)
_obs, _ = _env.reset()


def make_dummy_batch():
    def _t(x, dtype=torch.float32):
        return torch.tensor(x, dtype=dtype, device=device).unsqueeze(0)
    ctx = _t(_obs["context"])
    nf = _t(_obs["node_features"])
    ei = torch.tensor(_obs["edge_index"], dtype=torch.long, device=device)
    ea = _t(_obs["edge_attr"])
    ne = torch.tensor(_obs["n_edges"], dtype=torch.long, device=device)
    return ctx, nf, ei, ea, ne


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def model_size_mb(m):
    total_bytes = sum(p.numel() * p.element_size() for p in m.parameters())
    return total_bytes / (1024 ** 2)


def measure_latency(fn, n=1000, warmup=50):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)  # ms
    arr = np.array(times)
    return {"mean_ms": float(arr.mean()), "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)), "p99_ms": float(np.percentile(arr, 99)),
            "n_runs": n}


def main():
    ctx, nf, ei, ea, ne = make_dummy_batch()

    def forward():
        with torch.no_grad():
            model.select_action(ctx, nf, ei, ea, ne, deterministic=True)

    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 ** 2)
    latency = measure_latency(forward, n=1000)
    rss_after = proc.memory_info().rss / (1024 ** 2)

    # OptionCriticManager termination head: tiny extra forward pass
    state = torch.randn(1, cfg["model"]["context_output_dim"] + cfg["model"]["gat_output_dim"])
    dJdt = torch.zeros(1)

    def mgr_forward():
        with torch.no_grad():
            mgr.sample_termination(state, dJdt)

    mgr_latency = measure_latency(mgr_forward, n=1000)

    results = {
        "disclosure": "Measured on a local CPU development machine (not a dedicated "
                       "embedded/edge device). No physical edge hardware (e.g. Raspberry "
                       "Pi, microcontroller, Jetson) was available in this environment. "
                       "These numbers characterize CPU-only inference cost, intended as "
                       "a lower bound reference point, not a validated embedded-deployment "
                       "benchmark.",
        "platform": {
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__,
        },
        "ecog_hrlnet_full_model": {
            "param_count": count_params(model),
            "model_size_mb": model_size_mb(model),
            "inference_latency_ms": latency,
            "peak_rss_mb_during_run": max(rss_before, rss_after),
        },
        "option_critic_manager_head": {
            "param_count": count_params(mgr),
            "model_size_mb": model_size_mb(mgr),
            "inference_latency_ms": mgr_latency,
        },
        "note_flops": "FLOPs not measured: no FLOP profiler (e.g. fvcore/ptflops) is "
                       "installed in this environment and a manual FLOP count for the "
                       "full graph-attention + hierarchical-PPO forward pass was not "
                       "performed; reporting a guessed FLOPs figure would violate the "
                       "no-fabrication rule, so it is left unreported rather than estimated.",
    }

    with open("phase3_results/problem6_edge_measurements.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
