from env import *
import d3rlpy
from d3rlpy.dataset import ReplayBuffer
from rl_utils import R_score
import matplotlib.pyplot as plt
from behavior_policies.itlinq import Policy as RandomPolicy

NUM_SCENARIOS = 10

all_R_scores = []

eval_ue_nums = [random.randint(10, 24) for _ in range(NUM_SCENARIOS)]
for i in range(NUM_SCENARIOS):
    env = Env(random_seed=i, ueNum=eval_ue_nums[i])

    done = False
    observations = env.struct_obv()

    states, actions, rewards = [], [], []

    R_scores = []

    policy = RandomPolicy(env)

    while not done:
        action = policy.policy(observations)
        discrete_action = action
        # action = policy.sample_action(np.array(observations[np.newaxis, ...]))[0]

        # take int, not float action and make sure it's in the action space
        # discrete_action = np.clip(np.round(action), 0, TOP_K).astype(int)
        next_obs, reward, done = env.step(discrete_action)

        states.append(observations)
        actions.append(discrete_action)
        rewards.append(reward)
        R_scores.append(R_score(env))

        observations = next_obs
    all_R_scores.append(R_scores)

all_R_scores = np.array(all_R_scores)
mean_R_scores = np.mean(all_R_scores, axis=0)
std_R_scores = np.std(all_R_scores, axis=0)

np.savetxt("plots/mean_R_scores_itlinq.txt", mean_R_scores)
np.savetxt("plots/std_R_scores_itlinq.txt", std_R_scores)

print(f"Final R_score: {mean_R_scores[-1]}")
plt.plot(mean_R_scores)
plt.fill_between(range(len(mean_R_scores)), mean_R_scores - std_R_scores, mean_R_scores + std_R_scores, alpha=0.2)
plt.xlabel('Time step')
plt.ylabel('R_score')
plt.title(f'R_score over time for ITLinQ (n={NUM_SCENARIOS})')
plt.show()
