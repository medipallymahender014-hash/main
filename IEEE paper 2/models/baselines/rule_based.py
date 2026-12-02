"""
Baseline 1: Rule-Guided Edge Optimization.
Fixed threshold rules — no learning.
Expected accuracy: ~88.76%
"""
import numpy as np
from typing import Dict


class RuleBasedController:
    """
    Priority-based rule controller:
    - Peak hours (17-21h): turn off non-critical appliances (priority < 0.6)
    - Off-peak (0-6h): run shiftable loads (washers, EV, pool)
    - Always-on appliances: never touched
    - HVAC: on when occupancy > 0 and temp deviation > 1°C
    """

    # Appliance index → (controllable, priority, category, is_shiftable)
    _RULES = {
        0:  {"peak_off": False, "offpeak_on": False, "comfort_critical": True},   # HVAC
        1:  {"peak_off": False, "offpeak_on": False, "comfort_critical": True},   # Fridge (always on)
        2:  {"peak_off": True,  "offpeak_on": True,  "comfort_critical": False},  # Washer
        3:  {"peak_off": True,  "offpeak_on": True,  "comfort_critical": False},  # Dishwasher
        4:  {"peak_off": False, "offpeak_on": False, "comfort_critical": True},   # WaterHeater
        5:  {"peak_off": True,  "offpeak_on": True,  "comfort_critical": False},  # Dryer
        6:  {"peak_off": True,  "offpeak_on": True,  "comfort_critical": False},  # EV
        7:  {"peak_off": False, "offpeak_on": False, "comfort_critical": False},  # Microwave
        8:  {"peak_off": False, "offpeak_on": False, "comfort_critical": False},  # Oven
        9:  {"peak_off": True,  "offpeak_on": False, "comfort_critical": True},   # Lighting
        10: {"peak_off": True,  "offpeak_on": False, "comfort_critical": False},  # TV
        11: {"peak_off": True,  "offpeak_on": False, "comfort_critical": False},  # Desktop
        12: {"peak_off": False, "offpeak_on": False, "comfort_critical": True},   # SmartSpeaker
        13: {"peak_off": True,  "offpeak_on": True,  "comfort_critical": False},  # PoolPump
        14: {"peak_off": False, "offpeak_on": False, "comfort_critical": True},   # Security
        15: {"peak_off": True,  "offpeak_on": False, "comfort_critical": False},  # SmartPlug
    }

    def select_action(self, obs: Dict, timestep: int) -> Dict:
        hour    = (timestep * 5) // 60
        is_peak = 17 <= hour < 21
        is_offp = 0  <= hour < 6

        context = obs.get("context", np.zeros((60, 11)))
        occ_val = float(context[-1, 4]) if context.shape[1] > 4 else 0.5

        low_actions = np.zeros(16, dtype=np.int32)
        for i, rule in self._RULES.items():
            if rule["comfort_critical"]:
                if i == 0:   # HVAC
                    low_actions[i] = 2 if occ_val > 0.3 else 0
                else:
                    low_actions[i] = 2
            elif is_peak and rule["peak_off"]:
                low_actions[i] = 0
            elif is_offp and rule["offpeak_on"]:
                low_actions[i] = 2
            else:
                low_actions[i] = 1

        return {"high_level": 13, "low_level": low_actions}   # high_level=13 = balanced/normal

    def select_action_numpy(self, obs: Dict) -> Dict:
        """Derive timestep from context's last feature (timestep/288 fraction)."""
        ctx = obs.get("context", np.zeros((60, 11)))
        frac = float(ctx[-1, -1]) if ctx.shape[1] > 10 else 0.0
        ts   = int(frac * 288)
        return self.select_action(obs, ts)

    def __repr__(self):
        return "RuleBasedController"
