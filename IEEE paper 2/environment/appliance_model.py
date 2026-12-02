"""
Appliance state-machine model for the smart home environment.
Each appliance has: name, category, power range, controllability, room, priority.
State: OFF=0, LOW=1, FULL=2  (actions map directly to states)
"""
from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


# Appliance categories
CAT_THERMAL   = 0
CAT_ALWAYS_ON = 1
CAT_SHIFTABLE = 2
CAT_BURST     = 3
CAT_DIMMABLE  = 4

# Room IDs
ROOM_BEDROOM  = 0
ROOM_KITCHEN  = 1
ROOM_LIVING   = 2
ROOM_BATHROOM = 3
ROOM_GARAGE   = 4

STATE_OFF  = 0
STATE_LOW  = 1
STATE_FULL = 2


@dataclass
class ApplianceSpec:
    name: str
    category: int
    power_low_w: float          # watts in LOW mode
    power_full_w: float         # watts in FULL mode
    controllable: bool
    room: int
    priority: float             # 0=low importance, 1=critical
    flexibility: float          # how easily it can be shifted (0=rigid,1=flexible)
    duty_cycle_min: int         # minimum ON duration in timesteps
    comfort_weight: float       # how much this appliance contributes to comfort
    temp_sensitivity: float     # 0-1, sensitivity to outdoor temperature


APPLIANCE_SPECS = [
    ApplianceSpec("HVAC",           CAT_THERMAL,   800,  3500, True,  ROOM_LIVING,   0.9, 0.4, 3,  0.9, 0.9),
    ApplianceSpec("Refrigerator",   CAT_ALWAYS_ON, 80,   180,  False, ROOM_KITCHEN,  1.0, 0.0, 0,  0.8, 0.1),
    ApplianceSpec("WashingMachine", CAT_SHIFTABLE, 300,  1800, True,  ROOM_BATHROOM, 0.5, 0.8, 6,  0.3, 0.0),
    ApplianceSpec("Dishwasher",     CAT_SHIFTABLE, 400,  1600, True,  ROOM_KITCHEN,  0.4, 0.7, 5,  0.3, 0.0),
    ApplianceSpec("WaterHeater",    CAT_THERMAL,   1000, 3800, True,  ROOM_BATHROOM, 0.7, 0.5, 4,  0.7, 0.3),
    ApplianceSpec("Dryer",          CAT_SHIFTABLE, 600,  4500, True,  ROOM_BATHROOM, 0.4, 0.8, 8,  0.2, 0.0),
    ApplianceSpec("EVCharger",      CAT_SHIFTABLE, 2000, 7000, True,  ROOM_GARAGE,   0.6, 0.9, 6,  0.4, 0.0),
    ApplianceSpec("Microwave",      CAT_BURST,     0,    1200, False, ROOM_KITCHEN,  0.8, 0.0, 0,  0.5, 0.0),
    ApplianceSpec("Oven",           CAT_BURST,     0,    2500, False, ROOM_KITCHEN,  0.7, 0.0, 0,  0.6, 0.0),
    ApplianceSpec("Lighting",       CAT_DIMMABLE,  60,   500,  True,  ROOM_LIVING,   0.6, 0.6, 1,  0.7, 0.0),
    ApplianceSpec("Television",     CAT_DIMMABLE,  40,   220,  True,  ROOM_LIVING,   0.4, 0.5, 1,  0.5, 0.0),
    ApplianceSpec("Desktop",        CAT_DIMMABLE,  30,   350,  True,  ROOM_BEDROOM,  0.3, 0.4, 1,  0.3, 0.0),
    ApplianceSpec("SmartSpeaker",   CAT_ALWAYS_ON, 5,    20,   False, ROOM_LIVING,   0.5, 0.0, 0,  0.2, 0.0),
    ApplianceSpec("PoolPump",       CAT_SHIFTABLE, 0,    1400, True,  ROOM_GARAGE,   0.2, 0.9, 4,  0.1, 0.2),
    ApplianceSpec("SecuritySystem", CAT_ALWAYS_ON, 10,   50,   False, ROOM_LIVING,   1.0, 0.0, 0,  0.9, 0.0),
    ApplianceSpec("SmartPlug",      CAT_DIMMABLE,  10,   400,  True,  ROOM_BEDROOM,  0.2, 0.5, 1,  0.2, 0.0),
]

assert len(APPLIANCE_SPECS) == 16, "Must have exactly 16 appliances"


class Appliance:
    def __init__(self, spec: ApplianceSpec, rng: np.random.Generator):
        self.spec = spec
        self.rng = rng
        self.state = STATE_OFF
        self.duty_cycle_counter = 0
        self.time_since_change = 0
        self.energy_today_kwh = 0.0
        self.comfort_level = 1.0

    def reset(self) -> None:
        if not self.spec.controllable:
            self.state = STATE_FULL
        else:
            self.state = STATE_OFF
        self.duty_cycle_counter = 0
        self.time_since_change = 0
        self.energy_today_kwh = 0.0
        self.comfort_level = 1.0

    def step(self, action: int, dt_minutes: float = 5.0) -> Tuple[float, float]:
        """Execute action; return (energy_kwh, comfort_violation)."""
        if not self.spec.controllable:
            action = STATE_FULL

        # Enforce minimum duty cycle (can't turn off mid-cycle)
        if (self.state != STATE_OFF
                and action == STATE_OFF
                and self.duty_cycle_counter < self.spec.duty_cycle_min):
            action = self.state

        prev = self.state
        self.state = action
        if prev != self.state:
            self.time_since_change = 0
        else:
            self.time_since_change += 1

        if self.state != STATE_OFF:
            self.duty_cycle_counter += 1
        else:
            self.duty_cycle_counter = 0

        power_w = self._current_power()
        energy_kwh = power_w * (dt_minutes / 60.0) / 1000.0
        self.energy_today_kwh += energy_kwh

        comfort_violation = self._compute_comfort_violation()
        return energy_kwh, comfort_violation

    def _current_power(self) -> float:
        if self.state == STATE_OFF:
            return 0.0
        elif self.state == STATE_LOW:
            return self.spec.power_low_w
        else:
            return self.spec.power_full_w

    def _compute_comfort_violation(self) -> float:
        if self.spec.category == CAT_ALWAYS_ON and self.state == STATE_OFF:
            return 1.0 * self.spec.comfort_weight
        if self.spec.priority >= 0.8 and self.state == STATE_OFF:
            return 0.5 * self.spec.comfort_weight
        return 0.0

    def get_node_features(self, room_occupancy: np.ndarray,
                          peak_hour: bool, user_pref: float) -> np.ndarray:
        """Return 32-dim node feature vector."""
        f = np.zeros(32, dtype=np.float32)
        # 0-2: state one-hot
        f[self.state] = 1.0
        # 3: power level normalized
        f[3] = self._current_power() / max(self.spec.power_full_w, 1.0)
        # 4: priority
        f[4] = self.spec.priority
        # 5: flexibility
        f[5] = self.spec.flexibility
        # 6: duty cycle remaining (normalized)
        remaining = max(0, self.spec.duty_cycle_min - self.duty_cycle_counter)
        f[6] = remaining / max(self.spec.duty_cycle_min, 1)
        # 7: energy today (normalized to 10 kWh max)
        f[7] = min(self.energy_today_kwh / 10.0, 1.0)
        # 8-12: room one-hot
        f[8 + self.spec.room] = 1.0
        # 13-17: category one-hot
        f[13 + self.spec.category] = 1.0
        # 18: controllable
        f[18] = float(self.spec.controllable)
        # 19: power range max normalized (to 8000 W)
        f[19] = self.spec.power_full_w / 8000.0
        # 20: time since state change (normalized to 288 steps)
        f[20] = min(self.time_since_change / 288.0, 1.0)
        # 21: comfort contribution
        f[21] = self.spec.comfort_weight
        # 22: occupancy of its room
        f[22] = float(room_occupancy[self.spec.room])
        # 23: peak hour flag
        f[23] = float(peak_hour)
        # 24: temperature sensitivity
        f[24] = self.spec.temp_sensitivity
        # 25: user preference
        f[25] = user_pref
        # 26-31: zeros (padding)
        return f
