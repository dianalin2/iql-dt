from env import *
from behavior_policies import random, greedy, tdm, itlinq, sac
import os
import h5py
from rl_utils import R_score

NUM_SCENARIOS = 10

with h5py.File('dataset_trajectory.h5', 'r') as f:
    observations = f['observations'][:]
    actions = f['actions'][:]
    rewards = f['rewards'][:]

# Function to save trajectory data
def save_trajectory(env: Env, bp, observations: np.ndarray, actions: np.ndarray, rewards: np.ndarray):
    if not os.path.exists('trajectories'):
        os.makedirs('trajectories')

    filename = f'trajectories/trajectory_{env.random_seed}.h5'
    with h5py.File(filename, 'w') as f:
        f.create_dataset('observations', data=observations)
        f.create_dataset('actions', data=actions)
        f.create_dataset('rewards', data=rewards)
        f.attrs['policy'] = bp.__class__.__name__
        f.attrs['behavior_policy'] = bp.__class__.__module__ + '.' + bp.__class__.__name__
        f.attrs['random_seed'] = env.random_seed
        f.attrs['ap_num'] = env.apNum
        f.attrs['R_score'] = R_score(env)
        f.attrs['id'] = f"{env.random_seed}_{bp.__class__.__module__}.{bp.__class__.__name__}"
    
for policy_num, bps in enumerate([sac.Policy
                                #   itlinq.Policy
                                  ]):
    bp_type = bps
    print(f"Using behavior policy: {bp_type.__module__}.{bp_type.__name__}")

    for i in range(NUM_SCENARIOS):
        env = Env(random_seed=i + policy_num * NUM_SCENARIOS)

        bp = bp_type(env)

        done = False
        observations = env.struct_obv()

        states, actions, rewards = [], [], []

        while not done:
            action = bp.policy(observations)
            print(action)
            observations, reward, done = env.step(action)

            if bp.prev_rewards is not None:
                bp.set_rewards(reward)

            states.append(observations)
            actions.append(action)
            rewards.append(reward)

        save_trajectory(env, bp, np.array(states), np.array(actions), np.array(rewards))
