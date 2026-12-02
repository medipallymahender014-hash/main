"""
Edge deployment utilities: TorchScript export and INT8 quantization.
Makes ECOG-HRLNet suitable for resource-constrained edge devices.
"""
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


def export_torchscript(model: nn.Module, save_path: str, example_inputs: tuple) -> str:
    """Trace and export model as TorchScript for edge inference."""
    model.eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, example_inputs, strict=False)
    torch.jit.save(traced, save_path)
    size_mb = Path(save_path).stat().st_size / 1e6
    print(f"TorchScript exported to {save_path} ({size_mb:.2f} MB)")
    return save_path


def quantize_dynamic(model: nn.Module, save_path: str) -> nn.Module:
    """Apply dynamic INT8 quantization to Linear layers."""
    model.eval()
    quantized = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear, nn.GRU},
        dtype=torch.qint8,
    )
    torch.save(quantized.state_dict(), save_path)
    size_mb = Path(save_path).stat().st_size / 1e6
    print(f"Quantized model saved to {save_path} ({size_mb:.2f} MB)")
    return quantized


def profile_inference(model: nn.Module, example_inputs: tuple, n_runs: int = 100) -> dict:
    """Measure inference latency on current device."""
    import time
    model.eval()
    with torch.no_grad():
        # Warmup
        for _ in range(5):
            model(*example_inputs)
        # Time
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model(*example_inputs)
        elapsed = (time.perf_counter() - t0) / n_runs * 1000.0

    params  = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Avg inference latency: {elapsed:.2f} ms | Params: {params:.2f}M")
    return {"latency_ms": round(elapsed, 3), "params_M": round(params, 3)}


def get_model_size_mb(model: nn.Module) -> float:
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.tell() / 1e6, 2)
