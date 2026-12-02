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
cells.append(md("""## 11. Table II: Simulation Design Parameters (real values, `config/config_sci.yaml`)

`training.episodes` is set to **200** here (equal budget across all 6 RL trainings
below), matching the real, equal-budget methodology already used for the paper's
Table VII (the original Flat-PPO baseline in Table VI was retrained at 200 episodes
for exactly this reason -- see the paper's Table VII caption)."""))
cells.append(code('''CFG_SCI = {
    "simulation": {"horizon_hours": 24, "timestep_minutes": 5, "strategic_interval_minutes": 60,
                   "n_appliances": 16, "n_rooms": 5, "n_users": 1, "history_window": 60},
    "training": {"episodes": 200, "warmup_episodes": 10, "batch_size": 256,
                 "replay_buffer_size": 10000, "seed": 42, "device": "auto"},
    "model": {"context_input_dim": 11, "context_hidden_dim": 256, "context_output_dim": 256,
              "gat_node_dim": 32, "gat_hidden_dim": 128, "gat_output_dim": 128, "gat_heads": 4,
              "gat_dropout": 0.1, "combined_dim": 384, "manager_hidden": [256, 128],
              "worker_hidden": [256, 128], "action_embed_dim": 64, "n_high_actions": 27,
              "n_low_actions": 3, "n_total_nodes": 22},
    "ppo": {"learning_rate": 1.0e-4, "weight_decay": 1.0e-5, "gamma": 0.95, "gae_lambda": 0.95,
            "clip_epsilon": 0.2, "entropy_coef": 0.01, "value_loss_coef": 0.5,
            "max_grad_norm": 1.0, "n_update_epochs": 4, "manager_update_interval": 12},
    "reward": {"alpha": 0.7, "beta": 0.3, "gamma_peak": 0.5, "peak_limit_kw": 5.0},
}

print("Table II -- Simulation Design Parameters (real config_sci.yaml values):")
print(f"  Simulation Horizon             : 24-hour residential cycle")
print(f"  Real Load-Group Graph Nodes    : 22 (16 appliances + 5 rooms + 1 user)")
print(f"  Low-Level Decision Interval    : 5 minutes")
print(f"  Strategic Update Interval      : 60 minutes")
print(f"  Learning Rate                  : {CFG_SCI[\'ppo\'][\'learning_rate\']:.0e} (Adam optimizer)")
print(f"  Discount Factor                : {CFG_SCI[\'ppo\'][\'gamma\']}")
print(f"  Training Episodes (this run)   : {CFG_SCI[\'training\'][\'episodes\']} (equal budget, all 6 RL configs)")
print(f"  Execution Mode                 : Edge-only inference")'''))

# ============================================================================
cells.append(md("""## 12. Train All 6 Real RL Configurations From Scratch (200 episodes each)

**Table VI's 5 methods**: `RuleBasedController` (no training), `FlatRLPolicy`,
`ContextAdaptivePolicy`, `GraphAwarePolicy`, STAGE-Net (`ECOGHRLNet`, full).

**Table VII's 4 configurations** (ablations of STAGE-Net itself): Flat PPO (reuses
the `FlatRLPolicy` training above), Graph PPO (`ECOGHRLNet` with the Manager
bypassed -- fixed high-level action, Worker-only PPO update, a faithful equivalent
of the real `ablation_runner.py`'s `no_hierarchy` handling), Hierarchical PPO
(`ECOGHRLNet(ablation="no_graph")`, a real, directly-supported ablation mode), and
STAGE-Net (full -- same trained model as Table VI's STAGE-Net row).

**This cell is the slow part of the notebook.** 6 real trainings x 200 episodes."""))
cells.append(code('''N_EPISODES = CFG_SCI["training"]["episodes"]
WARMUP = CFG_SCI["training"]["warmup_episodes"]
BATCH = CFG_SCI["training"]["batch_size"]
training_reward_curves = {}

def train_flat_policy(name, seed):
    set_env_seed = seed
    torch.manual_seed(seed); np.random.seed(seed)
    env = SmartHomeEnv(CFG_SCI, rng_seed=seed)
    model = FlatRLPolicy().to(DEVICE)
    opt = Adam(model.parameters(), lr=CFG_SCI["ppo"]["learning_rate"], weight_decay=CFG_SCI["ppo"]["weight_decay"])
    buf = FlatBuffer(CFG_SCI["training"]["replay_buffer_size"])
    rewards = []
    for ep in range(N_EPISODES):
        r, e, c = _run_flat(env, model, buf, DEVICE, warmup=(ep < WARMUP))
        if ep >= WARMUP and len(buf) >= BATCH:
            _ppo_update_flat(model, opt, buf, DEVICE, clip=CFG_SCI["ppo"]["clip_epsilon"],
                              ent_c=CFG_SCI["ppo"]["entropy_coef"], val_c=CFG_SCI["ppo"]["value_loss_coef"],
                              max_grad=CFG_SCI["ppo"]["max_grad_norm"], epochs=CFG_SCI["ppo"]["n_update_epochs"], batch=BATCH)
        rewards.append(r)
        if (ep + 1) % 25 == 0: print(f"  [{name}] ep {ep+1:3d}/{N_EPISODES} | r={r:.2f}")
    return model, np.array(rewards)

def train_context_adaptive(name, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    env = SmartHomeEnv(CFG_SCI, rng_seed=seed)
    model = ContextAdaptivePolicy().to(DEVICE)
    opt = Adam(model.parameters(), lr=CFG_SCI["ppo"]["learning_rate"], weight_decay=CFG_SCI["ppo"]["weight_decay"])
    buf = FlatBuffer(CFG_SCI["training"]["replay_buffer_size"])
    rewards = []
    for ep in range(N_EPISODES):
        r, e, c = _run_flat(env, model, buf, DEVICE, warmup=(ep < WARMUP))
        if ep >= WARMUP and len(buf) >= BATCH:
            _ppo_update_flat(model, opt, buf, DEVICE, clip=CFG_SCI["ppo"]["clip_epsilon"],
                              ent_c=CFG_SCI["ppo"]["entropy_coef"], val_c=CFG_SCI["ppo"]["value_loss_coef"],
                              max_grad=CFG_SCI["ppo"]["max_grad_norm"], epochs=CFG_SCI["ppo"]["n_update_epochs"], batch=BATCH)
        rewards.append(r)
        if (ep + 1) % 25 == 0: print(f"  [{name}] ep {ep+1:3d}/{N_EPISODES} | r={r:.2f}")
    return model, np.array(rewards)

def train_graph_aware(name, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    env = SmartHomeEnv(CFG_SCI, rng_seed=seed)
    model = GraphAwarePolicy(CFG_SCI).to(DEVICE)
    opt = Adam(model.parameters(), lr=CFG_SCI["ppo"]["learning_rate"], weight_decay=CFG_SCI["ppo"]["weight_decay"])
    buf = GraphBuffer(CFG_SCI["training"]["replay_buffer_size"])
    rewards = []
    for ep in range(N_EPISODES):
        r, e, c = _run_graph(env, model, buf, DEVICE, warmup=(ep < WARMUP))
        if ep >= WARMUP and len(buf) >= BATCH:
            _ppo_update_graph(model, opt, buf, DEVICE, clip=CFG_SCI["ppo"]["clip_epsilon"],
                               ent_c=CFG_SCI["ppo"]["entropy_coef"], val_c=CFG_SCI["ppo"]["value_loss_coef"],
                               max_grad=CFG_SCI["ppo"]["max_grad_norm"], epochs=CFG_SCI["ppo"]["n_update_epochs"], batch=BATCH)
        rewards.append(r)
        if (ep + 1) % 25 == 0: print(f"  [{name}] ep {ep+1:3d}/{N_EPISODES} | r={r:.2f}")
    return model, np.array(rewards)

def train_ecog(name, seed, ablation="full", freeze_manager=False):
    """freeze_manager=True implements the real 'no_hierarchy' ablation: the
    Manager's suggested action is ignored (fixed high_level=13=balanced) and
    only the Worker is PPO-updated -- matching ablation_runner.py's documented
    behavior for that configuration."""
    torch.manual_seed(seed); np.random.seed(seed)
    env = SmartHomeEnv(CFG_SCI, rng_seed=seed)
    model = ECOGHRLNet(CFG_SCI, ablation=ablation).to(DEVICE)
    trainer = PPOTrainer(model, CFG_SCI, DEVICE)
    rewards = []
    for ep in range(N_EPISODES):
        warmup = ep < WARMUP
        obs, _ = env.reset(); done = False; total_r = total_e = total_c = 0.0; ep_h_action = 13; step = 0
        while not done:
            ctx, nf, ei, ea, ne = _obs_to_tensors(obs, DEVICE)
            with torch.no_grad():
                if warmup:
                    ad = env.action_space.sample()
                    h_act = torch.LongTensor([13 if freeze_manager else ad["high_level"]]).to(DEVICE)
                    l_act = torch.LongTensor(ad["low_level"]).unsqueeze(0).to(DEVICE)
                    h_lp = torch.zeros(1, device=DEVICE); l_lp = torch.zeros(1, device=DEVICE)
                    h_val = torch.zeros(1, device=DEVICE); l_val = torch.zeros(1, device=DEVICE)
                else:
                    fixed_h = torch.LongTensor([13]).to(DEVICE) if freeze_manager else None
                    result = model.select_action(ctx, nf, ei, ea, ne, high_action=fixed_h, deterministic=False)
                    h_act, l_act = result["high_action"], result["low_actions"]
                    h_lp, l_lp = result["high_log_prob"], result["low_log_prob"]
                    h_val, l_val = result["high_value"], result["low_value"]
            if step % MANAGER_INTERVAL == 0:
                ep_h_action = int(h_act[0].item())
            gym_action = {"high_level": ep_h_action, "low_level": l_act[0].cpu().numpy()}
            next_obs, reward, terminated, truncated, info = env.step(gym_action)
            done = terminated or truncated
            if not warmup:
                trainer.buffer.push(Transition(
                    context=obs["context"], node_features=obs["node_features"],
                    edge_index=obs["edge_index"][:, :int(obs["n_edges"][0])],
                    edge_attr=obs["edge_attr"][:int(obs["n_edges"][0])], n_edges=int(obs["n_edges"][0]),
                    high_action=ep_h_action, low_actions=gym_action["low_level"],
                    high_log_prob=float(h_lp[0].item()), low_log_prob=float(l_lp[0].item()),
                    high_value=float(h_val[0].item()), low_value=float(l_val[0].item()), reward=reward, done=done))
            obs = next_obs; total_r += reward; total_e += info["energy_kwh"]; total_c += info["comfort_viol"]; step += 1
        if not warmup and len(trainer.buffer) >= BATCH:
            trainer.update(skip_manager=freeze_manager)
        rewards.append(total_r)
        if (ep + 1) % 25 == 0: print(f"  [{name}] ep {ep+1:3d}/{N_EPISODES} | r={total_r:.2f}")
    return model, np.array(rewards)

print("Training functions defined. Starting 6 real trainings (this will take a while)...")'''))

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Part 3e written. Total cells:", len(cells))
