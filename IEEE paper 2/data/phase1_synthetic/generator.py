"""
Synthetic smart home dataset generator for Phase 1.
Generates per-episode rollout data compatible with the SmartHomeEnv.
Saves as compressed numpy archives (.npz) per household.
"""
import os
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from environment.smart_home_env import SmartHomeEnv, TIMESTEPS_PER_EPISODE, CONTEXT_DIM
from environment.graph_builder import N_NODES, NODE_DIM, EDGE_DIM


def generate_household_episodes(
    household_id: int,
    n_episodes: int,
    cfg: dict,
    split: str,
    save_dir: Path,
    seed: int = 42,
) -> Path:
    """Generate n_episodes for one household and save as .npz."""
    rng_seed = seed + household_id * 1000
    env = SmartHomeEnv(cfg, rng_seed=rng_seed)

    # Pre-allocate storage
    contexts      = np.zeros((n_episodes, TIMESTEPS_PER_EPISODE, CONTEXT_DIM), dtype=np.float32)
    node_feats    = np.zeros((n_episodes, TIMESTEPS_PER_EPISODE, N_NODES, NODE_DIM), dtype=np.float32)
    rewards       = np.zeros((n_episodes, TIMESTEPS_PER_EPISODE), dtype=np.float32)
    energies      = np.zeros((n_episodes, TIMESTEPS_PER_EPISODE), dtype=np.float32)
    comfort_viols = np.zeros((n_episodes, TIMESTEPS_PER_EPISODE), dtype=np.float32)
    labels        = np.zeros((n_episodes, TIMESTEPS_PER_EPISODE), dtype=np.int32)

    # Fixed graph topology for efficiency (rebuild dynamically at runtime, store static snapshot)
    edge_index_store = None
    edge_attr_store  = None

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=rng_seed + ep)
        ep_rewards = []

        for t in range(TIMESTEPS_PER_EPISODE):
            contexts[ep, t]   = obs["context"][-1]          # most recent context step
            node_feats[ep, t] = obs["node_features"]

            if edge_index_store is None:
                n_e = int(obs["n_edges"][0])
                edge_index_store = obs["edge_index"][:, :n_e].copy()
                edge_attr_store  = obs["edge_attr"][:n_e].copy()

            # Random policy during generation (agent will replay/learn from this data)
            action = env.action_space.sample()
            obs, reward, terminated, _, info = env.step(action)

            rewards[ep, t]       = reward
            energies[ep, t]      = info["energy_kwh"]
            comfort_viols[ep, t] = info["comfort_viol"]
            ep_rewards.append(reward)

        # Label: efficient (0) if reward in top-60th percentile of episode
        ep_threshold = np.percentile(ep_rewards, 40)
        labels[ep] = (rewards[ep] >= ep_threshold).astype(np.int32)

    save_path = save_dir / f"household_{household_id:03d}.npz"
    np.savez_compressed(
        save_path,
        contexts=contexts,
        node_features=node_feats,
        edge_index=edge_index_store,
        edge_attr=edge_attr_store,
        rewards=rewards,
        energies=energies,
        comfort_violations=comfort_viols,
        labels=labels,
        household_id=np.array([household_id]),
        split=np.array([split]),
    )
    return save_path


def generate_dataset(cfg: dict, output_root: str = "data/phase1_synthetic", seed: int = 42):
    root = Path(output_root)

    splits = {
        "train": cfg["simulation"]["n_households_train"],
        "val":   cfg["simulation"]["n_households_val"],
        "test":  cfg["simulation"]["n_households_test"],
    }
    episodes = {
        "train": cfg["training"]["episodes"],
        "val":   20,
        "test":  cfg["training"]["test_episodes"],
    }

    household_id = 0
    for split, n_households in splits.items():
        save_dir = root / split
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nGenerating {split}: {n_households} households × {episodes[split]} episodes")
        for _ in tqdm(range(n_households), desc=split):
            generate_household_episodes(
                household_id=household_id,
                n_episodes=episodes[split],
                cfg=cfg,
                split=split,
                save_dir=save_dir,
                seed=seed,
            )
            household_id += 1

    print(f"\nDataset saved to {root.resolve()}")


class SyntheticDataLoader:
    """Loads pre-generated synthetic household .npz files into batches."""

    def __init__(self, data_dir: str, split: str, batch_size: int = 256,
                 shuffle: bool = True, seed: int = 42):
        self.data_dir  = Path(data_dir) / split
        self.batch_size = batch_size
        self.shuffle    = shuffle
        self.rng        = np.random.default_rng(seed)
        self._load_all()

    def _load_all(self):
        files = sorted(self.data_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz files found in {self.data_dir}")

        all_contexts, all_nodes, all_labels, all_rewards = [], [], [], []
        for f in files:
            d = np.load(f, allow_pickle=False)
            T, S = d["contexts"].shape[0], d["contexts"].shape[1]
            # Flatten episodes × timesteps
            all_contexts.append(d["contexts"].reshape(T * S, -1))
            all_nodes.append(d["node_features"].reshape(T * S, *d["node_features"].shape[2:]))
            all_labels.append(d["labels"].reshape(-1))
            all_rewards.append(d["rewards"].reshape(-1))
            if not hasattr(self, "edge_index"):
                self.edge_index = d["edge_index"]
                self.edge_attr  = d["edge_attr"]

        self.contexts = np.concatenate(all_contexts, axis=0)
        self.nodes    = np.concatenate(all_nodes,    axis=0)
        self.labels   = np.concatenate(all_labels,   axis=0)
        self.rewards  = np.concatenate(all_rewards,  axis=0)
        self.n_samples = len(self.labels)
        self.indices   = np.arange(self.n_samples)

    def __len__(self) -> int:
        return self.n_samples // self.batch_size

    def __iter__(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)
        for start in range(0, self.n_samples - self.batch_size, self.batch_size):
            idx = self.indices[start: start + self.batch_size]
            yield {
                "context":       self.contexts[idx],
                "node_features": self.nodes[idx],
                "edge_index":    self.edge_index,
                "edge_attr":     self.edge_attr,
                "labels":        self.labels[idx],
                "rewards":       self.rewards[idx],
            }


if __name__ == "__main__":
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config_phase1.yaml")
    parser.add_argument("--output", default="data/phase1_synthetic")
    parser.add_argument("--seed",   type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    generate_dataset(cfg, args.output, args.seed)
