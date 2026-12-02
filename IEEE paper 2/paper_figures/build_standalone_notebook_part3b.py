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
cells.append(code('''# Device-interaction graph builder (verbatim from environment/graph_builder.py)
N_APPLIANCES_G = 16
N_ROOMS = 5
N_USER = 1
N_NODES = N_APPLIANCES_G + N_ROOMS + N_USER   # 22
NODE_DIM = 32
EDGE_DIM = 8

_CORR = np.array([
    [1.0, 0.1, 0.2, 0.2, 0.6, 0.1, 0.1, 0.1, 0.2, 0.4, 0.3, 0.1, 0.3, 0.1, 0.1, 0.1],
    [0.1, 1.0, 0.1, 0.3, 0.1, 0.1, 0.1, 0.4, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    [0.2, 0.1, 1.0, 0.1, 0.5, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    [0.2, 0.3, 0.1, 1.0, 0.1, 0.1, 0.1, 0.5, 0.4, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    [0.6, 0.1, 0.5, 0.1, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    [0.1, 0.1, 0.7, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.1, 0.1],
    [0.1, 0.4, 0.1, 0.5, 0.1, 0.1, 0.1, 1.0, 0.6, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    [0.2, 0.4, 0.1, 0.4, 0.1, 0.1, 0.1, 0.6, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
    [0.4, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.5, 0.3, 0.4, 0.1, 0.3, 0.2],
    [0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 1.0, 0.4, 0.5, 0.1, 0.2, 0.3],
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.4, 1.0, 0.3, 0.1, 0.1, 0.4],
    [0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.4, 0.5, 0.3, 1.0, 0.1, 0.2, 0.2],
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1],
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1, 1.0, 0.1],
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.4, 0.2, 0.1, 0.1, 1.0],
], dtype=np.float32)
CORR_THRESHOLD = 0.3

def build_graph(appliances, room_occupancy, user_features, context_step):
    node_features = _build_node_features(appliances, room_occupancy, user_features)
    edge_index, edge_attr = _build_edges(appliances, room_occupancy)
    return node_features, edge_index, edge_attr

def _build_node_features(appliances, room_occupancy, user_features):
    features = np.zeros((N_NODES, NODE_DIM), dtype=np.float32)
    peak_hour = bool(user_features[0] > 0.5)
    user_pref = float(user_features[2]) if len(user_features) > 2 else 0.5
    for i, app in enumerate(appliances):
        features[i] = app.get_node_features(room_occupancy, peak_hour, user_pref)
    for r in range(N_ROOMS):
        f = np.zeros(NODE_DIM, dtype=np.float32)
        f[0] = room_occupancy[r]; f[1 + r] = 1.0
        f[6] = float(np.mean([app.spec.comfort_weight for app in appliances if app.spec.room == r] or [0.5]))
        features[N_APPLIANCES_G + r] = f
    f = np.zeros(NODE_DIM, dtype=np.float32)
    f[:len(user_features)] = user_features
    features[N_APPLIANCES_G + N_ROOMS] = f
    return features

def _build_edges(appliances, room_occupancy):
    srcs, dsts, attrs = [], [], []
    def add_edge(i, j, weight, etype_elec, etype_spatial, etype_behav, co_occur, time_lag, corr, dist):
        attr = np.array([weight, etype_elec, etype_spatial, etype_behav, co_occur, time_lag, corr, dist], dtype=np.float32)
        srcs.append(i); dsts.append(j); attrs.append(attr)
        srcs.append(j); dsts.append(i); attrs.append(attr)
    for i in range(N_APPLIANCES_G):
        for j in range(i + 1, N_APPLIANCES_G):
            corr = float(_CORR[i, j])
            same_room = int(APPLIANCE_SPECS[i].room == APPLIANCE_SPECS[j].room)
            if corr >= CORR_THRESHOLD or same_room:
                weight = max(corr, 0.3 * same_room)
                add_edge(i, j, weight, float(corr >= CORR_THRESHOLD), float(same_room),
                          float(corr >= 0.4), corr, 0.0, corr, float(1 - same_room) * 0.5)
    for i, app in enumerate(appliances):
        room_node = N_APPLIANCES_G + app.spec.room
        occ = float(room_occupancy[app.spec.room])
        add_edge(i, room_node, occ, 0.0, 1.0, 0.0, occ, 0.0, 0.0, 0.0)
    user_node = N_APPLIANCES_G + N_ROOMS
    for r in range(N_ROOMS):
        room_node = N_APPLIANCES_G + r
        occ = float(room_occupancy[r])
        add_edge(room_node, user_node, occ, 0.0, 1.0, 1.0, occ, 0.0, 0.0, 0.0)
    if not srcs:
        srcs = list(range(N_NODES)); dsts = list(range(N_NODES))
        attrs = [np.zeros(EDGE_DIM, dtype=np.float32)] * N_NODES
    edge_index = np.array([srcs, dsts], dtype=np.int64)
    edge_attr = np.stack(attrs, axis=0).astype(np.float32)
    return edge_index, edge_attr
print("Graph builder loaded: 22-node device-interaction graph")'''))

cells.append(code('''# SmartHomeEnv (verbatim from environment/smart_home_env.py)
import gymnasium as gym
from gymnasium import spaces

TIMESTEPS_PER_EPISODE = 288
MANAGER_INTERVAL = 12
N_APPLIANCES = 16
HISTORY_WINDOW = 60
CONTEXT_DIM = 11

_PRICE_24H = np.array([
    0.08, 0.08, 0.08, 0.08, 0.08, 0.08,
    0.12, 0.18, 0.25, 0.30, 0.28, 0.22,
    0.18, 0.15, 0.13, 0.14, 0.18, 0.28,
    0.35, 0.35, 0.30, 0.22, 0.15, 0.10,
], dtype=np.float32)
_PRICE = np.repeat(_PRICE_24H, 12)

class SmartHomeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: dict, rng_seed: int = 42):
        super().__init__()
        self.cfg = cfg
        self.rng = np.random.default_rng(rng_seed)
        self.appliances = [Appliance(spec, self.rng) for spec in APPLIANCE_SPECS]
        r = cfg.get("reward", {})
        self.alpha = r.get("alpha", 0.7); self.beta = r.get("beta", 0.3)
        self.gamma_peak = r.get("gamma_peak", 0.5); self.peak_kw = r.get("peak_limit_kw", 5.0)
        self.timestep = 0
        self.room_occupancy = np.zeros(5, dtype=np.float32)
        self.outdoor_temp = 20.0; self.indoor_temp = 21.0
        self.comfort_setpoint = 22.0; self.user_budget_kwh = 20.0; self.budget_remaining = 20.0
        self.context_history = np.zeros((HISTORY_WINDOW, CONTEXT_DIM), dtype=np.float32)
        self.last_high_action = 0
        max_edges = N_NODES * N_NODES * 2
        self.observation_space = spaces.Dict({
            "context": spaces.Box(-np.inf, np.inf, (HISTORY_WINDOW, CONTEXT_DIM), np.float32),
            "node_features": spaces.Box(-np.inf, np.inf, (N_NODES, NODE_DIM), np.float32),
            "edge_index": spaces.Box(0, N_NODES - 1, (2, max_edges), np.int64),
            "edge_attr": spaces.Box(-np.inf, np.inf, (max_edges, EDGE_DIM), np.float32),
            "n_edges": spaces.Box(0, max_edges, (1,), np.int64),
        })
        self.action_space = spaces.Dict({
            "high_level": spaces.Discrete(27),
            "low_level": spaces.MultiDiscrete([3] * N_APPLIANCES),
        })

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.timestep = 0
        self.budget_remaining = self.rng.uniform(15.0, 25.0)
        self.user_budget_kwh = self.budget_remaining
        self.comfort_setpoint = self.rng.uniform(20.0, 24.0)
        self.outdoor_temp = self.rng.uniform(5.0, 35.0)
        self.indoor_temp = self.comfort_setpoint + self.rng.uniform(-1, 1)
        self.context_history = np.zeros((HISTORY_WINDOW, CONTEXT_DIM), dtype=np.float32)
        self.last_high_action = 0
        for app in self.appliances:
            app.reset()
        self._update_occupancy()
        return self._get_obs(), {}

    def step(self, action):
        high_level = int(action.get("high_level", 0))
        low_level = np.array(action["low_level"], dtype=np.int32)
        self.last_high_action = high_level
        self._decode_high_level(high_level)
        total_energy_kwh = total_comfort_viol = total_power_kw = 0.0
        for i, app in enumerate(self.appliances):
            act = int(low_level[i])
            energy, comfort_v = app.step(act, dt_minutes=5.0)
            total_energy_kwh += energy; total_comfort_viol += comfort_v
            total_power_kw += app._current_power() / 1000.0
        self.budget_remaining = max(0.0, self.budget_remaining - total_energy_kwh)
        self._update_temperature(total_power_kw)
        self.timestep += 1
        self._update_occupancy()
        reward = self._compute_reward(total_energy_kwh, total_comfort_viol, total_power_kw)
        self._push_context(total_energy_kwh, total_comfort_viol, total_power_kw)
        terminated = self.timestep >= TIMESTEPS_PER_EPISODE
        obs = self._get_obs()
        info = {"energy_kwh": total_energy_kwh, "comfort_viol": total_comfort_viol,
                "total_power_kw": total_power_kw, "budget_left": self.budget_remaining,
                "price": float(_PRICE[min(self.timestep, 287)])}
        return obs, float(reward), terminated, False, info

    def _compute_reward(self, energy_kwh, comfort_viol, power_kw):
        price = _PRICE[min(self.timestep, 287)]
        E_t = energy_kwh * price
        D_t = min(comfort_viol, 2.0)
        peak_penalty = max(0.0, power_kw - self.peak_kw) * self.gamma_peak * 0.05
        return -(self.alpha * E_t + self.beta * D_t + peak_penalty)

    def _decode_high_level(self, action):
        budget_mode = action % 3
        base_peak = self.cfg.get("reward", {}).get("peak_limit_kw", 5.0)
        if budget_mode == 0: self.peak_kw = base_peak * 0.7
        elif budget_mode == 2: self.peak_kw = base_peak * 1.3
        else: self.peak_kw = base_peak

    def _update_occupancy(self):
        hour = (self.timestep * 5) // 60
        if 7 <= hour < 9 or 17 <= hour < 21: p_occ = 0.9
        elif 9 <= hour < 17: p_occ = 0.3
        elif 0 <= hour < 6: p_occ = 0.95
        else: p_occ = 0.6
        for r in range(5):
            if self.rng.random() < 0.1:
                self.room_occupancy[r] = float(self.rng.random() < p_occ)

    def _update_temperature(self, power_kw):
        hour = (self.timestep * 5) / 60.0
        self.outdoor_temp = (20.0 + 10.0 * np.sin((hour - 6) * np.pi / 12.0) + self.rng.normal(0, 0.5))
        hvac_on = self.appliances[0].state != STATE_OFF
        if hvac_on:
            self.indoor_temp += 0.3 * (self.comfort_setpoint - self.indoor_temp)
        else:
            self.indoor_temp += 0.05 * (self.outdoor_temp - self.indoor_temp)
        self.indoor_temp = float(np.clip(self.indoor_temp, 10.0, 40.0))

    def _push_context(self, energy_kwh, comfort_viol, power_kw):
        hour = (self.timestep * 5) / 60.0
        price = float(_PRICE[min(self.timestep, 287)])
        occ_mean = float(np.mean(self.room_occupancy))
        ctx = np.array([
            np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0),
            (self.outdoor_temp - 20.0) / 20.0, (self.indoor_temp - self.comfort_setpoint) / 5.0,
            occ_mean, (price - 0.08) / 0.27, min(energy_kwh / 0.5, 1.0), comfort_viol,
            min(power_kw / 10.0, 1.0), self.budget_remaining / max(self.user_budget_kwh, 1.0),
            float(self.timestep) / TIMESTEPS_PER_EPISODE,
        ], dtype=np.float32)
        self.context_history = np.roll(self.context_history, -1, axis=0)
        self.context_history[-1] = ctx

    def _get_obs(self):
        user_feat = np.array([
            float((self.timestep * 5) // 60 in range(17, 22)),
            self.budget_remaining / max(self.user_budget_kwh, 1.0),
            0.7, min(abs(self.indoor_temp - self.comfort_setpoint) / 5.0, 1.0),
        ], dtype=np.float32)
        node_features, edge_index, edge_attr = build_graph(self.appliances, self.room_occupancy, user_feat, self.timestep)
        n_edges = edge_index.shape[1]
        max_e = self.observation_space["edge_index"].shape[1]
        ei_pad = np.zeros((2, max_e), dtype=np.int64); ea_pad = np.zeros((max_e, EDGE_DIM), dtype=np.float32)
        ei_pad[:, :n_edges] = edge_index; ea_pad[:n_edges, :] = edge_attr
        return {"context": self.context_history.copy(), "node_features": node_features,
                "edge_index": ei_pad, "edge_attr": ea_pad, "n_edges": np.array([n_edges], dtype=np.int64)}
print("SmartHomeEnv loaded")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 3b written. Total cells:", len(cells))
