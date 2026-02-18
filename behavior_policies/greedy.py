from env import TOP_K, Env
import numpy as np

class Policy:
    def __init__(self, env: Env):
        self.env = env

    def policy(self, observations: list[int]):
        if observations is None:
            return [0 for _ in range(TOP_K)]

        idx_per_ap = 2 * TOP_K
        observations_per_ap = [observations[idx_per_ap * i: idx_per_ap * (i + 1)] for i in range(self.env.apNum)]
        sinrs_per_ap = [obs[TOP_K:] for obs in observations_per_ap]

        return [np.argmax(sinrs) for sinrs in sinrs_per_ap]
