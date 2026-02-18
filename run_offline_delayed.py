import d3rlpy
from d3rlpy.dataset import ReplayBuffer
import h5py
import numpy as np
from env import *
from rl_utils import R_score

NUM_SCENARIOS = 10
DELAY = 50

with h5py.File('dataset_trajectory.h5', 'r') as f:
    observations = f['observations'][:]
    actions = f['actions'][:]
    rewards = f['rewards'][:]

timeouts = np.zeros_like(rewards)
timeouts[-1] = 1  # Mark the last step as a timeout

dataset = d3rlpy.dataset.MDPDataset(
    observations=observations,
    actions=actions,
    rewards=rewards,
    terminals=np.zeros_like(rewards),
    timeouts=timeouts,
    action_space=d3rlpy.ActionSpace.CONTINUOUS
)

all_R_scores = []

for i in range(NUM_SCENARIOS):
    iql = d3rlpy.algos.IQLConfig().create()

    def epoch_callback(epoch, logs):
        print(f"Epoch {epoch}: {logs}")

    iql.fit(dataset, n_steps=200, n_steps_per_epoch=5000, callback=epoch_callback)

    env = Env(random_seed=i + 300)

    buffer = d3rlpy.dataset.FIFOBuffer(limit=100000)

    # TransitionPicker component
    transition_picker = d3rlpy.dataset.BasicTransitionPicker()

    # TrajectorySlicer component
    trajectory_slicer = d3rlpy.dataset.BasicTrajectorySlicer()

    # WriterPreprocess component
    writer_preprocessor = d3rlpy.dataset.BasicWriterPreprocess()

    replay_buffer = ReplayBuffer(
        buffer=buffer,
        transition_picker=transition_picker,
        trajectory_slicer=trajectory_slicer,
        writer_preprocessor=writer_preprocessor,
        observation_signature=d3rlpy.dataset.components.Signature((np.float32, ), env.struct_obv().shape),
        action_signature=d3rlpy.dataset.components.Signature((np.float32, ), (env.apNum, )),
        reward_signature=d3rlpy.dataset.components.Signature((np.float32, ), (1, )),
        action_space=d3rlpy.ActionSpace.CONTINUOUS,
        action_size=env.apNum
    )

    done = False
    observations = env.struct_obv()

    states, actions, rewards = [], [], []
    future_actions = []

    R_scores = []

    while not done:
        action = iql.sample_action(np.array(observations[np.newaxis, ...]))[0]

        # take int, not float action and make sure it's in the action space
        discrete_action = np.clip(np.round(action), 0, TOP_K).astype(int)
        future_actions.append(discrete_action)
        if len(future_actions) >= DELAY:
            current_action, future_actions = future_actions[0], future_actions[1:]
        else:
            current_action = np.zeros_like(discrete_action)
        next_obs, reward, done = env.step(current_action)

        states.append(observations)
        actions.append(discrete_action)
        rewards.append(reward)
        R_scores.append(R_score(env))

        replay_buffer.append(observations, action, reward)

        if replay_buffer.transition_count > iql.batch_size:
            loss = iql.update(replay_buffer.sample_transition_batch(iql.batch_size))

        observations = next_obs
    all_R_scores.append(R_scores)

all_R_scores = np.array(all_R_scores)
mean_R_scores = np.mean(all_R_scores, axis=0)
std_R_scores = np.std(all_R_scores, axis=0)

# Output data for plotting
np.savetxt("plots/mean_R_scores_iql.txt", mean_R_scores)
np.savetxt("plots/std_R_scores_iql.txt", std_R_scores)

print(f"Final R_score: {mean_R_scores[-1]}")
plt.plot(mean_R_scores)
plt.fill_between(range(len(mean_R_scores)), mean_R_scores - std_R_scores, mean_R_scores + std_R_scores, alpha=0.2)
plt.xlabel('Time step')
plt.ylabel('R_score')
plt.title(f'R_score over time for IQL (n={NUM_SCENARIOS})')
plt.show()

# for epoch, logs in iql.fitter(dataset, n_steps=200, n_steps_per_epoch=5000):
#     epoch_callback(epoch, logs)
