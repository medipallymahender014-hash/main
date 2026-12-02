"""
Federated learning module — FedAvg with optional differential privacy noise.
Simulates multi-household policy sharing without raw data exchange.
"""
import copy
from typing import List, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from models.ecog_hrlnet import ECOGHRLNet


class FederatedAggregator:
    """
    Simulates N local edge devices running individual training rounds,
    then aggregates their weight deltas via FedAvg.
    """

    def __init__(
        self,
        global_model: ECOGHRLNet,
        n_households: int = 5,
        dp_noise_sigma: float = 0.01,
        device: torch.device = torch.device("cpu"),
    ):
        self.global_model  = global_model
        self.n_households  = n_households
        self.dp_sigma      = dp_noise_sigma
        self.device        = device
        self.round         = 0

    def aggregate(self, local_models: List[ECOGHRLNet]) -> Dict[str, float]:
        """
        Perform FedAvg: average the weight deltas from all participating households.
        Returns the aggregated update applied to global_model.
        """
        global_sd  = copy.deepcopy(self.global_model.state_dict())
        n          = len(local_models)
        if n == 0:
            return {}

        # Collect weight deltas
        deltas: List[Dict[str, torch.Tensor]] = []
        for local in local_models:
            local_sd = local.state_dict()
            delta    = {}
            for key in global_sd:
                if global_sd[key].dtype.is_floating_point:
                    delta[key] = local_sd[key] - global_sd[key]
                else:
                    delta[key] = torch.zeros_like(global_sd[key])
            deltas.append(delta)

        # FedAvg: mean of deltas + optional DP noise
        new_sd = copy.deepcopy(global_sd)
        total_delta_norm = 0.0
        for key in global_sd:
            if not global_sd[key].dtype.is_floating_point:
                continue
            avg_delta = torch.stack([d[key].float() for d in deltas]).mean(0)
            if self.dp_sigma > 0:
                avg_delta += torch.randn_like(avg_delta) * self.dp_sigma
            new_sd[key] = global_sd[key] + avg_delta
            total_delta_norm += avg_delta.norm().item()

        self.global_model.load_state_dict(new_sd)
        self.round += 1

        return {
            "fed_round":        self.round,
            "n_participants":   n,
            "avg_delta_norm":   round(total_delta_norm / max(len(global_sd), 1), 6),
        }

    def distribute(self) -> List[ECOGHRLNet]:
        """Send current global model copy to each household for local training."""
        local_models = []
        for _ in range(self.n_households):
            local = copy.deepcopy(self.global_model)
            local.to(self.device)
            local_models.append(local)
        return local_models

    def simulate_round(
        self,
        cfg: dict,
        env_seeds: Optional[List[int]] = None,
        local_episodes: int = 5,
    ) -> Dict[str, float]:
        """
        Full federated round:
        1. Distribute global model
        2. Each household trains for local_episodes
        3. Aggregate and return metrics
        """
        from environment.smart_home_env import SmartHomeEnv
        from training.ppo_trainer       import PPOTrainer
        from training.train_phase1      import run_episode

        if env_seeds is None:
            env_seeds = list(range(self.n_households))

        local_models = self.distribute()

        for i, local_model in enumerate(local_models):
            local_env     = SmartHomeEnv(cfg, rng_seed=env_seeds[i])
            local_trainer = PPOTrainer(local_model, cfg, self.device)
            for _ in range(local_episodes):
                run_episode(local_env, local_model, local_trainer, self.device)
                if len(local_trainer.buffer) >= cfg["training"]["batch_size"]:
                    local_trainer.update()

        return self.aggregate(local_models)
