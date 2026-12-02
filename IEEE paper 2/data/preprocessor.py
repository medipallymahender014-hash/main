"""
Phase 2 online dataset preprocessor.
Supports: UCI IHEPC, UK-DALE, REFIT
Outputs numpy arrays aligned to the synthetic dataset schema.
"""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


CONTEXT_DIM = 11
N_APPLIANCES = 16

# UCI IHEPC sub-meter → appliance category mapping
IHEPC_CHANNEL_MAP = {
    "Sub_metering_1": [2, 3, 5],   # kitchen → WashingMachine, Dishwasher, Dryer
    "Sub_metering_2": [7, 8],      # laundry/kitchen2 → Microwave, Oven
    "Sub_metering_3": [0, 4],      # water+HVAC → HVAC, WaterHeater
}


class UCIIHEPCPreprocessor:
    """Preprocess UCI Individual Household Electric Power Consumption dataset."""

    def __init__(self, raw_path: str, output_dir: str, resample: str = "5T"):
        self.raw_path   = Path(raw_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.resample   = resample

    def run(self, train_frac: float = 0.7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Full pipeline. Returns (contexts, node_features, labels).

        train_frac: fraction of the (chronologically ordered) data used to
        compute normalization statistics (max/min). Those stats are then
        applied to the *entire* dataframe, so val/test rows never leak into
        the normalization constants — only a train-split prefix does.
        """
        print("Loading UCI IHEPC...")
        df = self._load()
        df = self._resample(df)
        split_idx = int(len(df) * train_frac)
        df = self._add_context_features(df, split_idx)
        contexts = self._extract_contexts(df)
        node_features = self._build_node_features(df, split_idx)
        labels = self._generate_labels(df)

        # Drop edge rows where the future-shifted label is undefined (first
        # ~60 rows lack a past window, last row lacks a future value).
        valid = ~np.isnan(labels)
        contexts, node_features, labels = contexts[valid], node_features[valid], labels[valid].astype(np.int32)

        out = self.output_dir / "uci_processed.npz"
        np.savez_compressed(out, contexts=contexts, node_features=node_features, labels=labels)
        print(f"Saved processed UCI data to {out}  (train_frac={train_frac}, split_idx={split_idx})")
        return contexts, node_features, labels

    def _load(self) -> pd.DataFrame:
        df = pd.read_csv(
            self.raw_path,
            sep=";",
            parse_dates={"datetime": ["Date", "Time"]},
            dayfirst=True,
            na_values=["?"],
            low_memory=False,
        )
        df = df.set_index("datetime").sort_index()
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.dropna(how="all")
        return df

    def _resample(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.resample(self.resample).mean()
        # Forward-fill gaps ≤ 3 intervals (15 min)
        df = df.fillna(method="ffill", limit=3)
        df = df.dropna()
        return df

    def _add_context_features(self, df: pd.DataFrame, split_idx: Optional[int] = None) -> pd.DataFrame:
        df["hour"]        = df.index.hour + df.index.minute / 60.0
        df["sin_hour"]    = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["cos_hour"]    = np.cos(2 * np.pi * df["hour"] / 24.0)
        df["sin_dow"]     = np.sin(2 * np.pi * df.index.dayofweek / 7.0)
        df["cos_dow"]     = np.cos(2 * np.pi * df.index.dayofweek / 7.0)
        # Occupancy proxy: non-trivial power draw
        total_power = df.get("Global_active_power", df.iloc[:, 0])
        df["occupancy"]   = (total_power > 0.3).astype(float)
        df["price_proxy"] = self._tou_price(df.index.hour).values
        df["peak_hour"]   = ((df.index.hour >= 17) & (df.index.hour < 21)).astype(float)

        # Energy rolling sum per hour
        if "Global_active_power" in df.columns:
            df["energy_rate"] = df["Global_active_power"] / 12.0  # kW * (5min/60min) = kWh per 5-min
            # Normalize using max computed on the TRAIN split only (rows [0, split_idx)),
            # then apply to the whole dataframe — avoids val/test statistics leaking
            # into the normalization constant.
            train_max = (df["energy_rate"].iloc[:split_idx].max()
                         if split_idx is not None else df["energy_rate"].max())
            train_max = train_max if train_max and train_max > 0 else 1.0
            df["energy_rate_norm"] = (df["energy_rate"] / train_max).clip(0, 1)
        else:
            df["energy_rate_norm"] = 0.5

        return df

    def _tou_price(self, hours: pd.Index) -> pd.Series:
        # Must stay in sync with environment/smart_home_env.py's _PRICE_24H table
        # (same 24-hourly $/kWh schedule, reused here so the online preprocessing
        # pipeline and the RL environment agree on tariff pricing).
        _PRICE_24H = [
            0.08, 0.08, 0.08, 0.08, 0.08, 0.08,   # 00-06 off-peak
            0.12, 0.18, 0.25, 0.30, 0.28, 0.22,   # 06-12 morning peak
            0.18, 0.15, 0.13, 0.14, 0.18, 0.28,   # 12-18
            0.35, 0.35, 0.30, 0.22, 0.15, 0.10,   # 18-24 evening peak
        ]
        price_map = {h: _PRICE_24H[h] for h in range(24)}
        return pd.Series(hours.map(price_map).values)

    def _extract_contexts(self, df: pd.DataFrame) -> np.ndarray:
        cols = [
            "sin_hour", "cos_hour",
            "sin_dow", "cos_dow",
            "occupancy", "price_proxy", "energy_rate_norm",
        ]
        available = [c for c in cols if c in df.columns]
        ctx = df[available].values.astype(np.float32)
        # Pad to CONTEXT_DIM with zeros if needed
        if ctx.shape[1] < CONTEXT_DIM:
            pad = np.zeros((len(ctx), CONTEXT_DIM - ctx.shape[1]), dtype=np.float32)
            ctx = np.concatenate([ctx, pad], axis=1)
        return ctx[:, :CONTEXT_DIM]

    def _build_node_features(self, df: pd.DataFrame, split_idx: Optional[int] = None) -> np.ndarray:
        """Build 16-appliance × 32-feature node matrices per timestep."""
        T = len(df)
        feats = np.zeros((T, N_APPLIANCES, 32), dtype=np.float32)

        def _train_max(series: pd.Series) -> float:
            # Compute the normalization max on the TRAIN split only, so
            # val/test rows never influence the scale applied to themselves.
            s = series.iloc[:split_idx] if split_idx is not None else series
            m = s.max()
            return max(m, 1.0) if pd.notna(m) else 1.0

        # Fill sub-meter power for mapped appliances
        for col, app_ids in IHEPC_CHANNEL_MAP.items():
            if col in df.columns:
                power_norm = (df[col] / _train_max(df[col])).clip(upper=1.0).values
                for app_id in app_ids:
                    feats[:, app_id, 3] = power_norm.astype(np.float32)
                    # power state: on if power_norm > 0.1
                    feats[:, app_id, 2] = (power_norm > 0.1).astype(np.float32)  # FULL state

        # Fill remaining appliances with global power proxy
        if "Global_active_power" in df.columns:
            global_norm = (df["Global_active_power"] / _train_max(df["Global_active_power"])).clip(upper=1.0).values
            for app_id in range(N_APPLIANCES):
                if feats[:, app_id, 3].sum() == 0:
                    feats[:, app_id, 3] = global_norm.astype(np.float32) * 0.5

        return feats

    def _generate_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Binary label: 0=energy-efficient, 1=inefficient.

        Predicts the NEXT 5-minute interval's power state relative to a
        threshold computed from PAST power only (both shifted by one step
        relative to the current row), so a sample's contextual features at
        time t (which include current/past power info such as
        energy_rate_norm) never see the value used to build its own label —
        the label is a genuinely future quantity. Edge rows (first row: no
        past window; last row: no future value) get NaN and are dropped by
        the caller.
        """
        if "Global_active_power" in df.columns:
            power = df["Global_active_power"].values
        else:
            power = df.iloc[:, 0].values

        series = pd.Series(power)
        # Rolling 60-step (5h) percentile threshold computed on past values only
        past_threshold = series.shift(1).rolling(60, min_periods=12).quantile(0.40)
        future_power = series.shift(-1)
        labels = (future_power >= past_threshold).astype(float)
        labels[past_threshold.isna() | future_power.isna()] = np.nan
        return labels.values


class HybridDataLoader:
    """Combines synthetic + online data for Phase 2 training."""

    def __init__(
        self,
        synthetic_dir: str,
        online_processed_dir: str,
        split: str,
        batch_size: int = 256,
        synthetic_ratio: float = 0.6,
        seed: int = 42,
    ):
        from data.phase1_synthetic.generator import SyntheticDataLoader
        self.syn_loader = SyntheticDataLoader(synthetic_dir, split, batch_size, seed=seed)
        self.online_dir = Path(online_processed_dir)
        self.batch_size = batch_size
        self.syn_ratio  = synthetic_ratio
        self.rng        = np.random.default_rng(seed)
        self._load_online()

    def _load_online(self):
        files = list(self.online_dir.glob("*.npz"))
        if not files:
            print("Warning: no online data found, using synthetic only.")
            self._online_contexts = None
            self._online_nodes    = None
            return
        all_ctx, all_lbl, all_nodes = [], [], []
        for f in files:
            d = np.load(f)
            all_ctx.append(d["contexts"])
            all_lbl.append(d["labels"])
            all_nodes.append(d["node_features"])
        self._online_contexts = np.concatenate(all_ctx, axis=0)
        self._online_labels   = np.concatenate(all_lbl, axis=0)
        self._online_nodes    = np.concatenate(all_nodes, axis=0)
        self._online_idx      = np.arange(len(self._online_labels))

    def __iter__(self):
        n_syn    = int(self.batch_size * self.syn_ratio)
        n_online = self.batch_size - n_syn

        for syn_batch in self.syn_loader:
            if self._online_contexts is None or n_online == 0:
                yield syn_batch
                continue

            # Sample online batch
            idx = self.rng.choice(self._online_idx, size=n_online, replace=False)
            online_ctx = self._online_contexts[idx]
            online_lbl = self._online_labels[idx]

            # Pad/align online context to same shape as synthetic
            if online_ctx.shape[1] < syn_batch["context"].shape[1]:
                pad = np.zeros((n_online, syn_batch["context"].shape[1] - online_ctx.shape[1]),
                               dtype=np.float32)
                online_ctx = np.concatenate([online_ctx, pad], axis=1)

            # Use the real appliance node features loaded from the online npz files.
            if self._online_nodes is not None:
                online_nodes = self._online_nodes[idx].astype(np.float32)
                # Pad/align shape to match synthetic node_features if needed
                target_shape = syn_batch["node_features"].shape[1:]
                if online_nodes.shape[1:] != target_shape:
                    aligned = np.zeros((n_online, *target_shape), dtype=np.float32)
                    slices = tuple(slice(0, min(a, b)) for a, b in
                                   zip(online_nodes.shape[1:], target_shape))
                    aligned[(slice(None),) + slices] = online_nodes[(slice(None),) + slices]
                    online_nodes = aligned
            else:
                online_nodes = np.zeros((n_online, *syn_batch["node_features"].shape[1:]), np.float32)

            # Domain tag: synthetic=0, online=1 (appended to context)
            syn_dom   = np.zeros((n_syn, 1),    dtype=np.float32)
            onl_dom   = np.ones((n_online, 1),  dtype=np.float32)

            merged = {
                "context":       np.concatenate([syn_batch["context"][:n_syn], online_ctx], axis=0),
                "node_features": np.concatenate([syn_batch["node_features"][:n_syn], online_nodes]),
                "edge_index":    syn_batch["edge_index"],
                "edge_attr":     syn_batch["edge_attr"],
                "labels":        np.concatenate([syn_batch["labels"][:n_syn], online_lbl]),
                "rewards":       np.concatenate([syn_batch["rewards"][:n_syn],
                                                 np.zeros(n_online, np.float32)]),
                "domain_tag":    np.concatenate([syn_dom, onl_dom], axis=0),
            }
            yield merged


if __name__ == "__main__":
    import argparse, yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="config/config_phase2.yaml")
    parser.add_argument("--dataset", default="uci_ihepc")
    parser.add_argument("--train_frac", type=float, default=0.7,
                        help="Fraction of chronologically-ordered rows used to compute "
                             "normalization stats (train split only).")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.dataset == "uci_ihepc":
        raw_path = cfg["online_data"]["datasets"]["uci_ihepc"]["path"]
        out_dir  = "data/phase2_hybrid/online_processed"
        proc = UCIIHEPCPreprocessor(raw_path, out_dir)
        proc.run(train_frac=args.train_frac)
