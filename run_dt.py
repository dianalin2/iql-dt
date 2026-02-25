from env import *
import d3rlpy
from rl_utils import R_score
import matplotlib.pyplot as plt
import h5py
import numpy as np

all_R_scores = []

with h5py.File('dataset_trajectory.h5', 'r') as f:
    print(f.keys())
    observations = f['observations'][:]
    actions = f['actions'][:]
    rewards = f['rewards'][:]
    terminals = f['terminals'][:]
    timeouts = f['timeouts'][:]

dataset = d3rlpy.dataset.MDPDataset(
    observations=observations,
    actions=actions,
    rewards=rewards,
    terminals=terminals,
    timeouts=timeouts,
    action_space=d3rlpy.ActionSpace.CONTINUOUS
)

R_scores = []
std_R_scores = []

dt = d3rlpy.algos.DecisionTransformerConfig().create()

eval_ue_nums = [random.randint(10, 24) for _ in range(10)]

def epoch_callback(algo, epoch, total_steps, R_scores=R_scores, std_R_scores=std_R_scores):
    if total_steps % 5000 == 0:
        print(f"Epoch {epoch} completed. Evaluating...")
    else:
        return

    env = Env(random_seed=epoch + 300)
    observations, done = env.struct_obv(), False

    eval_scores = []
    for test_seed in range(10):
        eval_env = Env(random_seed=test_seed, ueNum=eval_ue_nums[test_seed])
        done = False

        obs = eval_env.struct_obv()
        reward = 0

        worker = algo.as_stateful_wrapper(target_return=10)
        while not done:
            action = worker.predict(np.array(observations), reward)
            discrete_action = np.clip(np.round(action), 0, TOP_K).astype(int)
            obs, reward, done = eval_env.step(discrete_action)
        eval_scores.append(R_score(eval_env))
    R_scores.append(np.mean(eval_scores))
    std_R_scores.append(np.std(eval_scores))
    print(f"Epoch {epoch}: R_score = {R_scores[-1]} ± {std_R_scores[-1]}")

dt.fit(dataset, n_steps=5 * 5000, n_steps_per_epoch=5000, callback=epoch_callback)

print(f"Final R_score: {R_scores[-1]}")

R_scores = np.array(R_scores)
std_R_scores = np.array(std_R_scores)

# Output data for plotting
np.savetxt("plots/mean_R_scores_dt.txt", R_scores)
np.savetxt("plots/std_R_scores_dt.txt", std_R_scores)

plt.plot(R_scores)
plt.fill_between(range(len(R_scores)), R_scores - std_R_scores, R_scores + std_R_scores, alpha=0.2)
plt.xlabel('Time step')
plt.ylabel('R_score')
plt.title(f'R_score over time for Decision Transformer (n={len(R_scores)})')
plt.show()
