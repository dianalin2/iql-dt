from env import *
from behavior_policies import random, greedy, tdm, itlinq
import os
import h5py
from rl_utils import R_score

NUM_SCENARIOS = 10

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
    
for policy_num, bps in enumerate([random.Policy, greedy.Policy, tdm.Policy,
                                  itlinq.Policy
                                  ]):
    bp_type = bps
    print(f"Using behavior policy: {bp_type.__module__}.{bp_type.__name__}")

    for i in range(NUM_SCENARIOS):
        env = Env(random_seed=i + policy_num * NUM_SCENARIOS)

        bp = bp_type(env)

        done = False
        states, actions, rewards = [], [], []
        current_observations = env.struct_obv()

        while not done:
            states.append(current_observations)
            action = bp.policy(current_observations)
            actions.append(action)

            current_observations, reward, done = env.step(action)

            rewards.append(reward)

        save_trajectory(env, bp, np.array(states), np.array(actions), np.array(rewards))
