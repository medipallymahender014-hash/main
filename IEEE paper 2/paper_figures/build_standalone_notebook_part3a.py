import json
import uuid

NB_PATH = r"C:\Users\kalya\PD\STAGE_Net_Colab\STAGE_Net_Full_Colab.ipynb"


def md(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)
cells = nb["cells"]

# ============================================================================
cells.append(md("""## 7. Path B -- Real SmartHomeEnv + Appliance Model + 22-Node Device Graph

Verbatim from `environment/appliance_model.py`, `environment/graph_builder.py`,
`environment/smart_home_env.py`. Note: the PPO/RL side of STAGE-Net uses a
**22-node** graph (16 appliances + 5 rooms + 1 user, from `graph_builder.py`) --
a different, separate graph construction from Path A's 7-of-16-node UCI mapping
above. This is a real distinction in the production code, not a simplification."""))
cells.append(code('''from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Optional, Any

CAT_THERMAL, CAT_ALWAYS_ON, CAT_SHIFTABLE, CAT_BURST, CAT_DIMMABLE = 0, 1, 2, 3, 4
ROOM_BEDROOM, ROOM_KITCHEN, ROOM_LIVING, ROOM_BATHROOM, ROOM_GARAGE = 0, 1, 2, 3, 4
STATE_OFF, STATE_LOW, STATE_FULL = 0, 1, 2

@dataclass
class ApplianceSpec:
    name: str
    category: int
    power_low_w: float
    power_full_w: float
    controllable: bool
    room: int
    priority: float
    flexibility: float
    duty_cycle_min: int
    comfort_weight: float
    temp_sensitivity: float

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
assert len(APPLIANCE_SPECS) == 16

class Appliance:
    def __init__(self, spec: ApplianceSpec, rng: np.random.Generator):
        self.spec = spec; self.rng = rng
        self.state = STATE_OFF; self.time_since_change = 0
        self.duty_cycle_counter = 0; self.energy_today_kwh = 0.0

    def reset(self):
        self.state = STATE_OFF; self.time_since_change = 0
        self.duty_cycle_counter = 0; self.energy_today_kwh = 0.0

    def step(self, action: int, dt_minutes: float = 5.0) -> Tuple[float, float]:
        if not self.spec.controllable:
            action = STATE_FULL
        if (self.state != STATE_OFF and action == STATE_OFF
                and self.duty_cycle_counter < self.spec.duty_cycle_min):
            action = self.state
        prev = self.state
        self.state = action
        self.time_since_change = 0 if prev != self.state else self.time_since_change + 1
        self.duty_cycle_counter = self.duty_cycle_counter + 1 if self.state != STATE_OFF else 0
        power_w = self._current_power()
        energy_kwh = power_w * (dt_minutes / 60.0) / 1000.0
        self.energy_today_kwh += energy_kwh
        comfort_violation = self._compute_comfort_violation()
        return energy_kwh, comfort_violation

    def _current_power(self) -> float:
        if self.state == STATE_OFF: return 0.0
        elif self.state == STATE_LOW: return self.spec.power_low_w
        else: return self.spec.power_full_w

    def _compute_comfort_violation(self) -> float:
        if self.spec.category == CAT_ALWAYS_ON and self.state == STATE_OFF:
            return 1.0 * self.spec.comfort_weight
        if self.spec.priority >= 0.8 and self.state == STATE_OFF:
            return 0.5 * self.spec.comfort_weight
        return 0.0

    def get_node_features(self, room_occupancy, peak_hour, user_pref):
        f = np.zeros(32, dtype=np.float32)
        f[self.state] = 1.0
        f[3] = self._current_power() / max(self.spec.power_full_w, 1.0)
        f[4] = self.spec.priority
        f[5] = self.spec.flexibility
        f[6] = self.spec.comfort_weight
        f[7] = self.spec.temp_sensitivity
        f[8] = float(self.spec.category)
        f[9] = float(self.spec.room)
        f[10] = float(self.spec.controllable)
        f[11] = room_occupancy[self.spec.room] if self.spec.room < len(room_occupancy) else 0.0
        f[12] = float(peak_hour)
        f[13] = user_pref
        f[14] = self.time_since_change / 288.0
        f[15] = self.duty_cycle_counter / max(self.spec.duty_cycle_min, 1)
        return f
print("Appliance model: 16 real appliances loaded")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 3a written. Total cells:", len(cells))
