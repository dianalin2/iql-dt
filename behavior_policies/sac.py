import d3rlpy
from env import Env
import numpy as np

class Policy:
    def __init__(self, env: Env):
        self.env = env
        self.sac = d3rlpy.algos.SACConfig().create()
        self.prev_obs = None
        self.prev_rewards = None
    
    def policy(self, observations: list[int]):
        if observations is None:
            return [0 for _ in range(len(observations))]
        
        if self.prev_obs is None:
            self.prev_obs = observations
            return [0 for _ in range(len(observations))]

        # Convert observations to the format expected by the SAC model
        obs = np.array(observations).reshape(1, -1)

        # Get transitions
        transition = {
            'observations': np.array(self.prev_obs).reshape(1, -1),
            'actions': np.array([0 for _ in range(len(observations))]).reshape(1, -1),
            'rewards': np.array(self.prev_rewards).reshape(1, -1),
            'next_observations': obs,
            'terminals': np.array([False]).reshape(1, -1)
        }
        self.sac.append(transition)
        
        # Get action from the SAC model
        batch = d3rlpy.dataset.TransitionMiniBatch(
            observations=np.array(self.prev_obs).reshape(1, -1),
            actions=np.array([0 for _ in range(len(observations))]).reshape(1, -1),
            rewards=np.array(self.prev_rewards).reshape(1, -1),
            next_observations=obs,
            terminals=np.array([False]).reshape(1, -1)
        )
        loss = self.sac.update()

        # Return the action as a list
        action = self.sac.predict(obs).tolist()

        return action

    def set_rewards(self, rewards: list[float]):
        self.prev_rewards = rewards
