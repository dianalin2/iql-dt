from env import *
import d3rlpy
from rl_utils import R_score
import matplotlib.pyplot as plt
from dt.decision_transformer import DecisionTransformer
import h5py
from dt.act_trainer import ActTrainer
import numpy as np

NUM_SCENARIOS = 10
MAX_SEQ_LEN = 20
BATCH_SIZE = 64
LR = 1e-4
DELAY = 50 # number of steps to delay the reward

all_R_scores = []

with h5py.File('dataset_trajectory.h5', 'r') as f:
    observations = f['observations'][:]
    actions = f['actions'][:]
    rewards = f['rewards'][:]
    print(f.keys())
    returns_to_go = f['returns_to_go'][:]

    # normalize returns_to_go
    rtg_scale = np.max(returns_to_go)
    returns_to_go = returns_to_go / rtg_scale

obs_dim = observations.shape[1]
action_dim = actions.shape[1] if len(actions.shape) > 1 else 1

def get_batch(batch_size=BATCH_SIZE, max_len=MAX_SEQ_LEN):
    """
    Returns:
      states: [B, S, obs_dim]
      actions: [B, S, act_dim]
      rewards: [B, S]
      rtg: [B, S, 1]  # normalized returns-to-go
      timesteps: [B, S] (long)
      attention_mask: [B, S] (long, 1 valid, 0 pad)
    """
    idxs = np.random.randint(0, len(observations) - max_len, size=batch_size)

    s_batch, a_batch, r_batch, rtg_batch, t_batch, attn_batch = [], [], [], [], [], []

    for idx in idxs:
        s = observations[idx:idx+max_len]   # shape maybe < max_len
        a = actions[idx:idx+max_len]
        r = rewards[idx:idx+max_len]
        rtg = returns_to_go[idx:idx+max_len]   # assumed precomputed per timestep

        seq_len = len(s)

        if seq_len < max_len:
            pad_len = max_len - seq_len
            s = np.vstack([np.zeros((pad_len, obs_dim)), s])
            a = np.vstack([np.zeros((pad_len, action_dim)), a])
            r = np.concatenate([np.zeros(pad_len), r])
            rtg = np.concatenate([np.zeros(pad_len), rtg])
            t = np.concatenate([np.zeros(pad_len, dtype=np.int64), np.arange(seq_len, dtype=np.int64)])
            attn = np.concatenate([np.zeros(pad_len, dtype=np.int64), np.ones(seq_len, dtype=np.int64)])
        else:
            t = np.arange(max_len, dtype=np.int64)
            attn = np.ones(max_len, dtype=np.int64)

        s_batch.append(s)
        a_batch.append(a)
        r_batch.append(r)
        # normalize RTG by rtg_scale
        rtg_batch.append(rtg[:, None])   # [S,1]
        t_batch.append(t)
        attn_batch.append(attn)

    # convert to torch tensors with correct dtype
    s_batch = torch.tensor(np.array(s_batch), dtype=torch.float32)        # [B,S,obs_dim]
    a_batch = torch.tensor(np.array(a_batch), dtype=torch.float32)        # [B,S,act_dim]
    r_batch = torch.tensor(np.array(r_batch), dtype=torch.float32)        # [B,S]
    rtg_batch = torch.tensor(np.array(rtg_batch), dtype=torch.float32)    # [B,S,1]
    t_batch = torch.tensor(np.array(t_batch), dtype=torch.long)           # [B,S]
    attn_batch = torch.tensor(np.array(attn_batch), dtype=torch.long)     # [B,S]

    return s_batch, a_batch, r_batch, rtg_batch, t_batch, attn_batch



buffer = d3rlpy.dataset.FIFOBuffer(limit=100000)

env = Env(random_seed=0)
# dt = DecisionTransformer(obs_dim, action_dim, hidden_size=128, n_layer=3, n_head=1, max_length=MAX_SEQ_LEN, action_tanh=True)
dt = DecisionTransformer(obs_dim, action_dim, hidden_size=128, n_layer=3, n_head=1, max_length=MAX_SEQ_LEN, action_tanh=False)
model = dt.transformer

optimizer = torch.optim.AdamW(dt.parameters(), lr=LR, weight_decay=1e-4)

trainer = ActTrainer(
    model=dt,
    optimizer=optimizer,
    batch_size=BATCH_SIZE,
    get_batch=get_batch,
    loss_fn=lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a)**2)
)

num_training_steps = 500  # adjust as needed
for step in range(num_training_steps):
    trainer.train_step()
    if step % 500 == 0:
        print(f"Training step {step} completed")

# save the model
torch.save(dt.state_dict(), "models/dt_delayed.pth")
dt = dt.eval()

# normalized_target_return = np.percentile(returns_to_go, 90)
# force expert
normalized_target_return = np.max(returns_to_go)
current_rtg = normalized_target_return 
# target_return = np.max(returns_to_go)

future_actions = []
for i in range(NUM_SCENARIOS):
    env = Env(random_seed=i)
    done = False
    obs = env.struct_obv()

    states = []
    actions_seq = []
    rewards_seq = []
    timesteps = []
    cumulative_reward = 0.0

    R_scores = []

    while not done:
        seq_len = len(states)
        # build inputs (lists)
        s_input = list(states[-MAX_SEQ_LEN:])
        a_input = list(actions_seq[-MAX_SEQ_LEN:])
        r_input = list(rewards_seq[-MAX_SEQ_LEN:])
        t_input = list(timesteps[-MAX_SEQ_LEN:])

        # if sequence is empty, create zero-length lists
        pad_len = MAX_SEQ_LEN - len(s_input)
        if pad_len > 0:
            s_input = [np.zeros(obs_dim)] * pad_len + s_input
            a_input = [np.zeros(action_dim)] * pad_len + a_input
            r_input = [0.0] * pad_len + r_input
            t_input = [0] * pad_len + t_input
            # rtg_seq = [0.0] * pad_len + rtg_seq

        # convert to arrays and add batch dim
        s_tensor = torch.tensor(np.array(s_input)).unsqueeze(0).float()
        a_tensor = torch.tensor(np.array(a_input)).unsqueeze(0).float()
        r_tensor = torch.tensor(np.array(r_input)).unsqueeze(0).float()
        # rtg_tensor = torch.tensor(np.array(rtg_seq)[:, None]).unsqueeze(0).float()
        rtg_tensor = torch.tensor([[normalized_target_return]] * MAX_SEQ_LEN).unsqueeze(0).float()
        t_tensor = torch.tensor(np.array(t_input)).unsqueeze(0).long()

        action = dt.get_action(s_tensor, a_tensor, r_tensor, rtg_tensor, t_tensor)
        action_np = action.detach().cpu().numpy()
        # discretize / clip as needed
        discrete_action = np.clip(np.round(action_np), 0, TOP_K).astype(int)

        future_actions.append(discrete_action)
        if len(future_actions) >= DELAY:
            current_action, future_actions = future_actions[0], future_actions[1:]
        else:
            current_action = np.zeros_like(discrete_action)

        next_obs, reward, done = env.step(current_action)
        reward = float(reward)
        cumulative_reward += float(reward)

        normalized_reward = reward / rtg_scale
        current_rtg = current_rtg - normalized_reward

        # append real scalars to sequences (for next step)
        states.append(obs)
        actions_seq.append(discrete_action.squeeze().tolist() if np.ndim(discrete_action) > 0 else int(discrete_action))
        rewards_seq.append(float(reward))
        timesteps.append(len(timesteps))
        obs = next_obs
        R_scores.append(R_score(env))
    all_R_scores.append(R_scores)

all_R_scores = np.array(all_R_scores)
mean_R_scores = np.mean(all_R_scores, axis=0)
std_R_scores = np.std(all_R_scores, axis=0)

np.savetxt("plots/mean_R_scores_dt.txt", mean_R_scores)
np.savetxt("plots/std_R_scores_dt.txt", std_R_scores)

print(f"Final R_score: {mean_R_scores[-1]}")
plt.plot(mean_R_scores)
plt.fill_between(range(len(mean_R_scores)), mean_R_scores - std_R_scores, mean_R_scores + std_R_scores, alpha=0.2)
plt.xlabel('Time step')
plt.ylabel('R_score')
plt.title(f'R_score over time for DT (n={NUM_SCENARIOS})')
plt.show()
