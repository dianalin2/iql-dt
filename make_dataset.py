import glob
import h5py
import math
import numpy as np
import json

trajectories = []
for file in glob.glob("trajectories/*.h5"):
    with h5py.File(file, 'r') as f:
        if f.attrs['behavior_policy'] not in ('behavior_policies.random.Policy',
                                             'behavior_policies.greedy.Policy',
                                             'behavior_policies.itlinq.Policy',
                                             'behavior_policies.tdm.Policy',):
            continue
        trajectory = {
            'observations': f['observations'][:],
            'actions': f['actions'][:],
            'rewards': f['rewards'][:],
            'policy': f.attrs['policy'],
            'behavior_policy': f.attrs['behavior_policy'],
            'random_seed': f.attrs['random_seed'],
            'ap_num': f.attrs['ap_num'],
            'R_score': f.attrs['R_score'],
            'id': f.attrs['id'],
            'returns_to_go': f['rewards'][:][::-1].cumsum()[::-1],
        }
        trajectories.append(trajectory)

all_trajectories_per_time_step = {}

for t in trajectories:
    for time_step in range(t['observations'].shape[0]):
        if time_step not in all_trajectories_per_time_step:
            all_trajectories_per_time_step[time_step] = []
        all_trajectories_per_time_step[time_step].append({
            'observations': t['observations'][time_step],
            'actions': t['actions'][time_step],
            'rewards': t['rewards'][time_step],
            'policy': t['policy'],
            'behavior_policy': t['behavior_policy'],
            'random_seed': t['random_seed'],
            'ap_num': t['ap_num'],
            'R_score': t['R_score'],
            'id': t['id'],
            'time': time_step,
            'returns_to_go': t['returns_to_go'][time_step],
        })

# sort trajectories by time
sorted_times = sorted(all_trajectories_per_time_step.keys())

trajectories_by_time = []
for time in sorted_times:
    trajectories_by_time.append(all_trajectories_per_time_step[time])

for t in trajectories_by_time[-1]:
    print(t['R_score'])

HARDCODED_PROBABILITY = True
if HARDCODED_PROBABILITY:
    PROBABILITIES = {
        'behavior_policies.random.Policy': 0.0,
        'behavior_policies.greedy.Policy': 0.0,
        'behavior_policies.itlinq.Policy': 100.0,
        'behavior_policies.tdm.Policy': 0.0,
    }

    P = { t['id']: PROBABILITIES[t['behavior_policy']] for t in trajectories_by_time[-1] }

    sum_probs = sum(P.values())
    P = { k: v / sum_probs for k, v in P.items() }
else:
    P = { t['id']: math.exp(t['R_score']) for t in trajectories_by_time[-1] }

    sum_P = sum(P.values())
    P = { k: v / sum_P for k, v in P.items() }

print(P)

dataset_trajectory = []
for i, t in enumerate(trajectories_by_time):
    chosen_bp = np.random.choice([tt['id'] for tt in t], p=[P[tt['id']] for tt in t])
    bp = next(tt for tt in t if tt['id'] == chosen_bp)
    trajectory = {
        'time': i,
        'bp_id': chosen_bp,
        'observations': bp['observations'],
        'actions': bp['actions'],
        'rewards': bp['rewards'],
        'returns_to_go': bp['returns_to_go'],
    }
    dataset_trajectory.append(trajectory)

dataset_observations = np.array([t['observations'] for t in dataset_trajectory])
dataset_actions = np.array([t['actions'] for t in dataset_trajectory])
dataset_rewards = np.array([t['rewards'] for t in dataset_trajectory])
dataset_returns_to_go = np.array([t['returns_to_go'] for t in dataset_trajectory])
dataset_bp_ids = np.array([t['bp_id'] for t in dataset_trajectory])

print(json.dumps(P, indent=2))

# regex all keys and add values together
key_value_pairs = {}
for key, value in P.items():
    key = key.split('_')[2]  # get behavior policy name only
    key_value_pairs[key] = key_value_pairs.get(key, 0) + value

print("Behavior Policy Distribution in Dataset:")
print(json.dumps(key_value_pairs, indent=2))

# Save the dataset trajectory
with h5py.File('dataset_trajectory.h5', 'w') as f:
    f.create_dataset('observations', data=dataset_observations)
    f.create_dataset('actions', data=dataset_actions)
    f.create_dataset('rewards', data=dataset_rewards)
    f.create_dataset('returns_to_go', data=dataset_returns_to_go)
    f.attrs['num_time_steps'] = len(dataset_trajectory)
    f.attrs['num_policies'] = len(P)
    f.attrs['policy_distribution'] = str(P)
    f.attrs['total_trajectories'] = len(trajectories)
