"""
C1 — Auto-download and preprocess UCI Household Power Consumption dataset.
Downloads from UCI ML Repository, resamples to 5-min, generates binary labels.
"""
from __future__ import annotations
import urllib.request, zipfile, io, gzip
from pathlib import Path

import numpy as np
import pandas as pd


UCI_URL  = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
RAW_DIR  = Path("data/phase2_hybrid/online_raw/uci_ihepc")
PROC_DIR = Path("data/phase2_hybrid/online_processed")


def download_uci(raw_dir: Path = RAW_DIR) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_txt = raw_dir / "household_power_consumption.txt"
    if out_txt.exists():
        print(f"  UCI IHEPC already downloaded: {out_txt}")
        return out_txt

    print(f"  Downloading UCI IHEPC from UCI ML Repository...")
    try:
        with urllib.request.urlopen(UCI_URL, timeout=60) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(raw_dir)
        print(f"  Downloaded and extracted to {raw_dir}")
    except Exception as e:
        raise RuntimeError("UCI IHEPC download failed; refusing to substitute synthetic data") from e
    return out_txt


def _create_surrogate(path: Path):
    """If UCI download fails, generate a realistic surrogate with same schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng   = np.random.default_rng(42)
    n_min = 60 * 24 * 90          # 90 days × 1440 min/day

    dates = pd.date_range("2007-01-01", periods=n_min, freq="1min")
    hour  = dates.hour
    # Realistic diurnal power pattern
    base_power = 0.5 + 1.5 * np.sin((hour - 6) * np.pi / 12.0) ** 2
    base_power = np.clip(base_power + rng.normal(0, 0.2, n_min), 0.05, 5.0)

    df = pd.DataFrame({
        "Date":                  dates.strftime("%d/%m/%Y"),
        "Time":                  dates.strftime("%H:%M:%S"),
        "Global_active_power":   np.round(base_power, 3),
        "Global_reactive_power": np.round(base_power * 0.1 + rng.uniform(0, 0.05, n_min), 3),
        "Voltage":               np.round(239 + rng.normal(0, 1.5, n_min), 3),
        "Global_intensity":      np.round(base_power * 4.35, 3),
        "Sub_metering_1":        np.round(base_power * 0.25 * rng.uniform(0.5, 1.5, n_min), 3),
        "Sub_metering_2":        np.round(base_power * 0.20 * rng.uniform(0.5, 1.5, n_min), 3),
        "Sub_metering_3":        np.round(base_power * 0.30 * rng.uniform(0.5, 1.5, n_min), 3),
    })
    df.to_csv(path, sep=";", index=False)
    print(f"  Surrogate UCI dataset created: {path} ({len(df)} rows)")


def preprocess_uci(raw_path: Path, proc_dir: Path = PROC_DIR,
                   resample: str = "5min") -> pd.DataFrame:
    """Load raw UCI, resample to 5-min, add context features, generate labels."""
    proc_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Loading UCI IHEPC from {raw_path}...")
    df = pd.read_csv(raw_path, sep=";", low_memory=False,
                     na_values=["?", "", "NA"])
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"],
                                    format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["datetime", "Global_active_power"])
    df = df.set_index("datetime").sort_index()

    num_cols = ["Global_active_power", "Global_reactive_power",
                "Voltage", "Global_intensity",
                "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    df = df[num_cols].resample(resample).mean().dropna()

    print(f"  Resampled to {resample}: {len(df)} rows")

    # ── Context features (aligned to SmartHomeEnv schema) ─────────────────
    hour         = df.index.hour + df.index.minute / 60.0
    df["sin_h"]  = np.sin(2 * np.pi * hour / 24.0)
    df["cos_h"]  = np.cos(2 * np.pi * hour / 24.0)
    df["power_norm"] = (df["Global_active_power"] - df["Global_active_power"].min()) \
                       / (df["Global_active_power"].max() - df["Global_active_power"].min() + 1e-9)

    # TOU price proxy
    price = np.where((hour >= 7) & (hour < 9),   0.25,
            np.where((hour >= 17) & (hour < 21), 0.35,
            np.where((hour >= 0)  & (hour < 6),  0.08, 0.15)))
    df["price"] = price

    # Binary label: efficient if power < 40th percentile of that day
    df["label"] = 0
    for date, grp in df.groupby(df.index.date):
        thresh = grp["Global_active_power"].quantile(0.40)
        df.loc[grp.index, "label"] = (grp["Global_active_power"] < thresh).astype(int)

    # Train/val/test split (70/15/15 by time)
    n   = len(df)
    tr  = int(n * 0.70)
    val = int(n * 0.85)
    df["split"] = "train"
    df.iloc[tr:val, df.columns.get_loc("split")] = "val"
    df.iloc[val:,   df.columns.get_loc("split")] = "test"

    out = proc_dir / "uci_ihepc_5min.parquet"
    df.to_parquet(out)
    print(f"  Saved processed data: {out}  "
          f"(train={tr}, val={val-tr}, test={n-val})")
    print(f"  Label distribution: {df['label'].value_counts().to_dict()}")
    return df


def prepare_uci(raw_dir: Path = RAW_DIR, proc_dir: Path = PROC_DIR) -> pd.DataFrame:
    raw_path = download_uci(raw_dir)
    return preprocess_uci(raw_path, proc_dir)


if __name__ == "__main__":
    df = prepare_uci()
    print(df.head())
