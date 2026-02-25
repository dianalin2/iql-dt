import glob
import h5py
import math
import numpy as np
import json

TOTAL_TARGET_EPISODES = 5000
RATIOS = {
    'behavior_policies.random.Policy': 1.00,
    'behavior_policies.itlinq.Policy': 0.00,
    'behavior_policies.greedy.Policy': 0.00,
    'behavior_policies.tdm.Policy': 0.00,
}

# Group all available files by their policy type
policy_groups = {k: [] for k in RATIOS.keys()}
files = glob.glob("trajectories/*.h5")

for file in files:
    with h5py.File(file, 'r') as f:
        bp_id = f.attrs.get('behavior_policy')
        if bp_id in policy_groups:
            policy_groups[bp_id].append(file)

print("Available trajectories per behavior policy:")
for bp_id, files in policy_groups.items():
    print(f"  {bp_id}: {len(files)} files")

final_observations = []
final_actions = []
final_rewards = []

final_terminals = []
final_timeouts = []

for bp_id, episodes in policy_groups.items():
    count = int(TOTAL_TARGET_EPISODES * RATIOS[bp_id] / sum(RATIOS.values()))
    if count == 0 or len(episodes) == 0:
        continue
    
    print(f"Adding {count} episodes from {bp_id}")
    
    # Randomly pick 'count' files from this policy (allows oversampling if you have few files)
    chosen_files = np.random.choice(episodes, size=count, replace=True)
    
    for file in chosen_files:
        with h5py.File(file, 'r') as f:
            obs = f['observations'][:]
            act = f['actions'][:]
            rew = f['rewards'][:]

            final_observations.append(obs)
            final_actions.append(act)
            final_rewards.append(rew)

            # Setup d3rlpy flags
            terms = np.zeros(len(rew))
            times = np.zeros(len(rew))
            times[-1] = 1 
            
            final_terminals.append(terms)
            final_timeouts.append(times)

# 3. Flatten lists into numpy arrays
dataset_observations = np.concatenate(final_observations, axis=0)
dataset_actions = np.concatenate(final_actions, axis=0)
dataset_rewards = np.concatenate(final_rewards, axis=0)
dataset_terminals = np.concatenate(final_terminals, axis=0)
dataset_timeouts = np.concatenate(final_timeouts, axis=0)

# 4. Save the consistent dataset
output_path = 'dataset_trajectory.h5'
with h5py.File(output_path, 'w') as f:
    f.create_dataset('observations', data=dataset_observations.astype(np.float32))
    f.create_dataset('actions', data=dataset_actions.astype(np.float32))
    f.create_dataset('rewards', data=dataset_rewards.astype(np.float32))
    f.create_dataset('terminals', data=dataset_terminals.astype(np.int32))
    f.create_dataset('timeouts', data=dataset_timeouts.astype(np.int32))
    
    f.attrs['total_episodes'] = TOTAL_TARGET_EPISODES
    f.attrs['policy_ratios'] = json.dumps(RATIOS)

print(f"Done! Saved {len(dataset_observations)} transitions to {output_path}")
