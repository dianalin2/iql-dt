from env import *
import d3rlpy
from rl_utils import R_score
import matplotlib.pyplot as plt
from dt.decision_transformer import DecisionTransformer
import h5py
from dt.act_trainer import ActTrainer
import numpy as np

NUM_SCENARIOS = 10

all_R_scores = []

with h5py.File('dataset_trajectory.h5', 'r') as f:
    observations = f['observations'][:]
    actions = f['actions'][:]
    rewards = f['rewards'][:]
    print(f.keys())
    returns_to_go = f['returns_to_go'][:]


env = Env(random_seed=0)

buffer = d3rlpy.dataset.FIFOBuffer(limit=100000)

dt = DecisionTransformer(env.struct_obv().shape[0], env.apNum, hidden_size=128, n_layer=3, n_head=1, max_length=20, action_tanh=True)

model = dt.transformer

def get_batch(batch_size):
    return (
        torch.tensor(observations[:batch_size]).float(),
        torch.tensor(actions[:batch_size]).float(),
        torch.tensor(rewards[:batch_size]).float(),
        None,
        torch.tensor(returns_to_go[:batch_size][np.newaxis, :]).float(),
        None,
        None,
    )

trainer = ActTrainer(
    model=dt,
    optimizer=torch.optim.AdamW(dt.parameters(), lr=1e-4, weight_decay=1e-4),
    batch_size=1,
    get_batch=get_batch,
    loss_fn=lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a)**2)
)

for i in range(len(observations)):
    trainer.train_step()

for i in range(NUM_SCENARIOS):
    env = Env(random_seed=i)

    done = False
    observations = env.struct_obv()

    states, actions, rewards, time = np.array([]), np.array([]), np.array([]), np.array([])

    R_scores = []

    while not done:
        action = dt.get_action(
            torch.tensor(states),
            torch.tensor(actions),
            None,
            torch.tensor(rewards),
            torch.tensor(time)
        ).detach().cpu().numpy()

        # take int, not float action and make sure it's in the action space
        discrete_action = np.clip(np.round(action), 0, TOP_K).astype(int)
        next_obs, reward, done = env.step(discrete_action)

        # states.append(observations)
        # actions.append(discrete_action)
        # rewards.append(reward)
        # time.append(len(time))
        states = np.concatenate([states, np.array([observations])], axis=0) if states.size else np.array([observations])
        actions = np.concatenate([actions, np.array([discrete_action])], axis=0) if actions.size else np.array([discrete_action])
        rewards = np.concatenate([rewards, np.array([reward])], axis=0) if rewards.size else np.array([reward])
        time = np.concatenate([time, np.array([len(time)])], axis=0) if time.size else np.array([0])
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
