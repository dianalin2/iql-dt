import random
from env import TOP_K, Env
import numpy as np

class Policy:
    def __init__(self, env: Env):
        self.env = env
        self.last_chosen = TOP_K

    def policy(self, observations: list[int]):
        if observations is None:
            return [0 for _ in range(TOP_K)]

        self.last_chosen = (self.last_chosen + 1) % TOP_K
        actions = [self.last_chosen for _ in range(self.env.apNum)]

        return actions
