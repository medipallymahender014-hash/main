"""
Builds the device interaction graph for ECOG-HRLNet.
Nodes: 16 appliances + 5 rooms + 1 user = 22 nodes (all with 32-dim features)
Edges: electrical correlation, spatial (same room), behavioral co-usage
Edge features: 8-dim
"""
from typing import Tuple, List
import numpy as np

from environment.appliance_model import APPLIANCE_SPECS, Appliance

N_APPLIANCES = 16
N_ROOMS      = 5
N_USER       = 1
N_NODES      = N_APPLIANCES + N_ROOMS + N_USER   # 22

NODE_DIM = 32
EDGE_DIM = 8

# Precomputed appliance-appliance electrical correlation matrix (symmetric)
# Values represent realistic co-usage or electrical dependence strengths [0,1]
_CORR = np.array([
    #  0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15
    [1.0, 0.1, 0.2, 0.2, 0.6, 0.1, 0.1, 0.1, 0.2, 0.4, 0.3, 0.1, 0.3, 0.1, 0.1, 0.1],  # 0 HVAC
    [0.1, 1.0, 0.1, 0.3, 0.1, 0.1, 0.1, 0.4, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # 1 Fridge
    [0.2, 0.1, 1.0, 0.1, 0.5, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # 2 Washer
    [0.2, 0.3, 0.1, 1.0, 0.1, 0.1, 0.1, 0.5, 0.4, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # 3 Dishwasher
    [0.6, 0.1, 0.5, 0.1, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # 4 WaterHeater
    [0.1, 0.1, 0.7, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # 5 Dryer
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.1, 0.1],  # 6 EV
    [0.1, 0.4, 0.1, 0.5, 0.1, 0.1, 0.1, 1.0, 0.6, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # 7 Microwave
    [0.2, 0.4, 0.1, 0.4, 0.1, 0.1, 0.1, 0.6, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # 8 Oven
    [0.4, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.5, 0.3, 0.4, 0.1, 0.3, 0.2],  # 9 Lighting
    [0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 1.0, 0.4, 0.5, 0.1, 0.2, 0.3],  # 10 TV
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.4, 1.0, 0.3, 0.1, 0.1, 0.4],  # 11 Desktop
    [0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.4, 0.5, 0.3, 1.0, 0.1, 0.2, 0.2],  # 12 Speaker
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1],  # 13 PoolPump
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1, 1.0, 0.1],  # 14 Security
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.4, 0.2, 0.1, 0.1, 1.0],  # 15 SmartPlug
], dtype=np.float32)

CORR_THRESHOLD = 0.3   # edge exists if correlation >= threshold


def build_graph(
    appliances: List[Appliance],
    room_occupancy: np.ndarray,   # (5,) float [0,1]
    user_features: np.ndarray,    # (4,) float
    context_step: int,            # current timestep for temporal info
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        node_features : (22, 32) float32
        edge_index    : (2, E)   int64
        edge_attr     : (E, 8)   float32
    """
    node_features = _build_node_features(appliances, room_occupancy, user_features)
    edge_index, edge_attr = _build_edges(appliances, room_occupancy)
    return node_features, edge_index, edge_attr


def _build_node_features(
    appliances: List[Appliance],
    room_occupancy: np.ndarray,
    user_features: np.ndarray,
) -> np.ndarray:
    features = np.zeros((N_NODES, NODE_DIM), dtype=np.float32)

    peak_hour = bool(user_features[0] > 0.5)
    user_pref = float(user_features[2]) if len(user_features) > 2 else 0.5

    # Appliance nodes
    for i, app in enumerate(appliances):
        features[i] = app.get_node_features(room_occupancy, peak_hour, user_pref)

    # Room nodes (indices 16-20)
    for r in range(N_ROOMS):
        f = np.zeros(NODE_DIM, dtype=np.float32)
        f[0] = room_occupancy[r]
        f[1 + r] = 1.0           # room type one-hot (5 rooms at indices 1-5)
        f[6] = float(np.mean([
            app.spec.comfort_weight
            for app in appliances
            if app.spec.room == r
        ] or [0.5]))
        features[N_APPLIANCES + r] = f

    # User node (index 21)
    f = np.zeros(NODE_DIM, dtype=np.float32)
    f[:len(user_features)] = user_features
    features[N_APPLIANCES + N_ROOMS] = f

    return features


def _build_edges(
    appliances: List[Appliance],
    room_occupancy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    srcs, dsts, attrs = [], [], []

    def add_edge(i, j, weight, etype_elec, etype_spatial, etype_behav,
                 co_occur, time_lag, corr, dist):
        attr = np.array([
            weight, etype_elec, etype_spatial, etype_behav,
            co_occur, time_lag, corr, dist,
        ], dtype=np.float32)
        srcs.append(i); dsts.append(j); attrs.append(attr)
        srcs.append(j); dsts.append(i); attrs.append(attr)  # bidirectional

    # Appliance-Appliance edges (correlation + spatial)
    for i in range(N_APPLIANCES):
        for j in range(i + 1, N_APPLIANCES):
            corr = float(_CORR[i, j])
            same_room = int(APPLIANCE_SPECS[i].room == APPLIANCE_SPECS[j].room)
            if corr >= CORR_THRESHOLD or same_room:
                weight = max(corr, 0.3 * same_room)
                add_edge(i, j, weight,
                         etype_elec=float(corr >= CORR_THRESHOLD),
                         etype_spatial=float(same_room),
                         etype_behav=float(corr >= 0.4),
                         co_occur=corr,
                         time_lag=0.0,
                         corr=corr,
                         dist=float(1 - same_room) * 0.5)

    # Appliance-Room edges
    for i, app in enumerate(appliances):
        room_node = N_APPLIANCES + app.spec.room
        occ = float(room_occupancy[app.spec.room])
        add_edge(i, room_node, occ,
                 etype_elec=0.0, etype_spatial=1.0, etype_behav=0.0,
                 co_occur=occ, time_lag=0.0, corr=0.0, dist=0.0)

    # Room-User edges
    user_node = N_APPLIANCES + N_ROOMS
    for r in range(N_ROOMS):
        room_node = N_APPLIANCES + r
        occ = float(room_occupancy[r])
        add_edge(room_node, user_node, occ,
                 etype_elec=0.0, etype_spatial=1.0, etype_behav=1.0,
                 co_occur=occ, time_lag=0.0, corr=0.0, dist=0.0)

    if not srcs:
        # Fallback: at least self-loops
        srcs = list(range(N_NODES))
        dsts = list(range(N_NODES))
        attrs = [np.zeros(EDGE_DIM, dtype=np.float32)] * N_NODES

    edge_index = np.array([srcs, dsts], dtype=np.int64)
    edge_attr  = np.stack(attrs, axis=0).astype(np.float32)
    return edge_index, edge_attr
