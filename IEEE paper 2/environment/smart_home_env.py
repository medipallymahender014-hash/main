"""
Gymnasium-compatible smart home environment for ECOG-HRLNet.
Observation: dict with context (T,F), node_features (N,32), edge_index (2,E), edge_attr (E,8)
Action: dict with high_level (int) and low_level (ndarray 16,)
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Any, Optional

from environment.appliance_model import (
    Appliance, APPLIANCE_SPECS,
    STATE_OFF, STATE_LOW, STATE_FULL,
)
from environment.graph_builder import build_graph, N_NODES, NODE_DIM, EDGE_DIM


TIMESTEPS_PER_EPISODE = 288   # 24h × 12 steps/h (5-min steps)
MANAGER_INTERVAL      = 12    # high-level decision every 12 low-level steps (60 min)
N_APPLIANCES          = 16
HISTORY_WINDOW        = 60    # timesteps of context history
CONTEXT_DIM           = 11    # features per timestep

# TOU price schedule (24h × 1, in $/kWh), repeated across 5-min slots
_PRICE_24H = np.array([
    0.08, 0.08, 0.08, 0.08, 0.08, 0.08,   # 00-06 off-peak
    0.12, 0.18, 0.25, 0.30, 0.28, 0.22,   # 06-12 morning peak
    0.18, 0.15, 0.13, 0.14, 0.18, 0.28,   # 12-18
    0.35, 0.35, 0.30, 0.22, 0.15, 0.10,   # 18-24 evening peak
], dtype=np.float32)

# Expand to per 5-min slot (288 slots)
_PRICE = np.repeat(_PRICE_24H, 12)   # 24*12=288


class SmartHomeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: dict, rng_seed: int = 42):
        super().__init__()
        self.cfg = cfg
        self.rng = np.random.default_rng(rng_seed)

        # Build appliance instances
        self.appliances = [Appliance(spec, self.rng) for spec in APPLIANCE_SPECS]

        # Reward coefficients
        r = cfg.get("reward", {})
        self.alpha      = r.get("alpha", 0.7)
        self.beta       = r.get("beta", 0.3)
        self.gamma_peak = r.get("gamma_peak", 0.5)
        self.peak_kw    = r.get("peak_limit_kw", 5.0)

        # State
        self.timestep         = 0
        self.room_occupancy   = np.zeros(5, dtype=np.float32)
        self.outdoor_temp     = 20.0
        self.indoor_temp      = 21.0
        self.comfort_setpoint = 22.0
        self.user_budget_kwh  = 20.0
        self.budget_remaining = 20.0
        self.context_history  = np.zeros((HISTORY_WINDOW, CONTEXT_DIM), dtype=np.float32)
        self.last_high_action = 0

        # Observation and action spaces
        max_edges = N_NODES * N_NODES * 2
        self.observation_space = spaces.Dict({
            "context":       spaces.Box(-np.inf, np.inf, (HISTORY_WINDOW, CONTEXT_DIM), np.float32),
            "node_features": spaces.Box(-np.inf, np.inf, (N_NODES, NODE_DIM), np.float32),
            "edge_index":    spaces.Box(0, N_NODES - 1, (2, max_edges), np.int64),
            "edge_attr":     spaces.Box(-np.inf, np.inf, (max_edges, EDGE_DIM), np.float32),
            "n_edges":       spaces.Box(0, max_edges, (1,), np.int64),
        })
        self.action_space = spaces.Dict({
            "high_level": spaces.Discrete(27),
            "low_level":  spaces.MultiDiscrete([3] * N_APPLIANCES),
        })

    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None
              ) -> Tuple[Dict, Dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.timestep = 0
        self.budget_remaining = self.rng.uniform(15.0, 25.0)
        self.user_budget_kwh  = self.budget_remaining
        self.comfort_setpoint = self.rng.uniform(20.0, 24.0)
        self.outdoor_temp     = self.rng.uniform(5.0, 35.0)
        self.indoor_temp      = self.comfort_setpoint + self.rng.uniform(-1, 1)
        self.context_history  = np.zeros((HISTORY_WINDOW, CONTEXT_DIM), dtype=np.float32)
        self.last_high_action = 0

        for app in self.appliances:
            app.reset()

        self._update_occupancy()
        obs = self._get_obs()
        return obs, {}

    # ------------------------------------------------------------------
    def step(self, action: Dict) -> Tuple[Dict, float, bool, bool, Dict]:
        high_level = int(action.get("high_level", 0))
        low_level  = np.array(action["low_level"], dtype=np.int32)

        self.last_high_action = high_level
        self._decode_high_level(high_level)

        total_energy_kwh    = 0.0
        total_comfort_viol  = 0.0
        total_power_kw      = 0.0

        for i, app in enumerate(self.appliances):
            act = int(low_level[i])
            energy, comfort_v = app.step(act, dt_minutes=5.0)
            total_energy_kwh   += energy
            total_comfort_viol += comfort_v
            total_power_kw     += app._current_power() / 1000.0

        self.budget_remaining = max(0.0, self.budget_remaining - total_energy_kwh)
        self._update_temperature(total_power_kw)
        self.timestep += 1
        self._update_occupancy()

        reward = self._compute_reward(total_energy_kwh, total_comfort_viol, total_power_kw)

        self._push_context(total_energy_kwh, total_comfort_viol, total_power_kw)

        terminated = self.timestep >= TIMESTEPS_PER_EPISODE
        obs = self._get_obs()

        info = {
            "energy_kwh":     total_energy_kwh,
            "comfort_viol":   total_comfort_viol,
            "total_power_kw": total_power_kw,
            "budget_left":    self.budget_remaining,
            "price":          float(_PRICE[min(self.timestep, 287)]),
        }
        return obs, float(reward), terminated, False, info

    # ------------------------------------------------------------------
    def _compute_reward(self, energy_kwh: float, comfort_viol: float, power_kw: float) -> float:
        price = _PRICE[min(self.timestep, 287)]
        E_t = energy_kwh * price           # kWh × $/kWh → cost per step
        D_t = min(comfort_viol, 2.0)       # cap comfort penalty per step
        peak_penalty = max(0.0, power_kw - self.peak_kw) * self.gamma_peak * 0.05
        return -(self.alpha * E_t + self.beta * D_t + peak_penalty)

    def _decode_high_level(self, action: int) -> None:
        budget_mode = action % 3            # 0=conservative,1=normal,2=aggressive
        op_mode     = (action // 3) % 3    # 0=eco,1=balanced,2=comfort
        prio_tier   = (action // 9) % 3    # 0=low,1=med,2=high
        # Adjust peak limit based on budget mode
        if budget_mode == 0:
            self.peak_kw = self.cfg.get("reward", {}).get("peak_limit_kw", 5.0) * 0.7
        elif budget_mode == 2:
            self.peak_kw = self.cfg.get("reward", {}).get("peak_limit_kw", 5.0) * 1.3
        else:
            self.peak_kw = self.cfg.get("reward", {}).get("peak_limit_kw", 5.0)

    def _update_occupancy(self) -> None:
        """Markov-chain occupancy: peaks in morning (7-9h) and evening (17-21h)."""
        hour = (self.timestep * 5) // 60
        if 7 <= hour < 9 or 17 <= hour < 21:
            p_occ = 0.9
        elif 9 <= hour < 17:
            p_occ = 0.3
        elif 0 <= hour < 6:
            p_occ = 0.95
        else:
            p_occ = 0.6

        for r in range(5):
            if self.rng.random() < 0.1:   # 10% chance of transition
                self.room_occupancy[r] = float(self.rng.random() < p_occ)

    def _update_temperature(self, power_kw: float) -> None:
        hour = (self.timestep * 5) / 60.0
        self.outdoor_temp = (20.0 + 10.0 * np.sin((hour - 6) * np.pi / 12.0)
                             + self.rng.normal(0, 0.5))
        # Thermal model: indoor drifts toward outdoor, HVAC pulls toward setpoint
        hvac_on = self.appliances[0].state != STATE_OFF
        if hvac_on:
            self.indoor_temp += 0.3 * (self.comfort_setpoint - self.indoor_temp)
        else:
            self.indoor_temp += 0.05 * (self.outdoor_temp - self.indoor_temp)
        self.indoor_temp = float(np.clip(self.indoor_temp, 10.0, 40.0))

    def _push_context(self, energy_kwh: float, comfort_viol: float, power_kw: float) -> None:
        hour     = (self.timestep * 5) / 60.0
        price    = float(_PRICE[min(self.timestep, 287)])
        occ_mean = float(np.mean(self.room_occupancy))
        ctx = np.array([
            np.sin(2 * np.pi * hour / 24.0),
            np.cos(2 * np.pi * hour / 24.0),
            (self.outdoor_temp - 20.0) / 20.0,
            (self.indoor_temp - self.comfort_setpoint) / 5.0,
            occ_mean,
            (price - 0.08) / 0.27,
            min(energy_kwh / 0.5, 1.0),
            comfort_viol,
            min(power_kw / 10.0, 1.0),
            self.budget_remaining / max(self.user_budget_kwh, 1.0),
            float(self.timestep) / TIMESTEPS_PER_EPISODE,
        ], dtype=np.float32)
        self.context_history = np.roll(self.context_history, -1, axis=0)
        self.context_history[-1] = ctx

    def _get_obs(self) -> Dict:
        user_feat = np.array([
            float((self.timestep * 5) // 60 in range(17, 22)),  # peak_hour
            self.budget_remaining / max(self.user_budget_kwh, 1.0),
            0.7,   # comfort tolerance (per-household, fixed here)
            min(abs(self.indoor_temp - self.comfort_setpoint) / 5.0, 1.0),
        ], dtype=np.float32)

        node_features, edge_index, edge_attr = build_graph(
            self.appliances, self.room_occupancy, user_feat, self.timestep
        )

        n_edges = edge_index.shape[1]
        max_e   = self.observation_space["edge_index"].shape[1]

        # Pad to max_edges
        ei_pad = np.zeros((2, max_e), dtype=np.int64)
        ea_pad = np.zeros((max_e, EDGE_DIM), dtype=np.float32)
        ei_pad[:, :n_edges] = edge_index
        ea_pad[:n_edges, :]  = edge_attr

        return {
            "context":       self.context_history.copy(),
            "node_features": node_features,
            "edge_index":    ei_pad,
            "edge_attr":     ea_pad,
            "n_edges":       np.array([n_edges], dtype=np.int64),
        }
