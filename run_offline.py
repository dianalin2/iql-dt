import d3rlpy
import h5py
import numpy as np
from env import *
from rl_utils import R_score

NUM_SCENARIOS = 10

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

iql = d3rlpy.algos.IQLConfig().create()

eval_ue_nums = [random.randint(10, 24) for _ in range(10)]

def epoch_callback(algo, epoch, total_steps, R_scores=R_scores, std_R_scores=std_R_scores):
    env = Env(random_seed=epoch + 300)
    observations, done = env.struct_obv(), False

    eval_scores = []
    for test_seed in range(10):
        eval_env = Env(random_seed=test_seed, ueNum=eval_ue_nums[test_seed])
        done = False
        obs = eval_env.struct_obv()
        while not done:
            action = iql.predict(np.array(observations[np.newaxis, ...]))[0]
            discrete_action = np.clip(np.round(action), 0, TOP_K).astype(int)
            obs, reward, done = eval_env.step(discrete_action)
        eval_scores.append(R_score(eval_env))
    R_scores.append(np.mean(eval_scores))
    std_R_scores.append(np.std(eval_scores))
    print(f"Epoch {epoch}: R_score = {R_scores[-1]} ± {std_R_scores[-1]}")

iql.fit(dataset, n_steps=100 * 5000, n_steps_per_epoch=5000, epoch_callback=epoch_callback)

plt.plot(R_scores)

R_scores = np.array(R_scores)
std_R_scores = np.array(std_R_scores)

# Output data for plotting
np.savetxt("plots/mean_R_scores_iql.txt", R_scores)
np.savetxt("plots/std_R_scores_iql.txt", std_R_scores)

# print(f"Final R_score: {R_scores[-1]}")
plt.fill_between(range(len(R_scores)), R_scores - std_R_scores, R_scores + std_R_scores, alpha=0.2)
plt.xlabel('Time step')
plt.ylabel('R_score')
plt.title(f'R_score over time for IQL (n={NUM_SCENARIOS})')
plt.show()
