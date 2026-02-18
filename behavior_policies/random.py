import random
from env import TOP_K, Env

class Policy:
    def __init__(self, env: Env):
        self.env = env

    def policy(self, observations: list[int]):
        return [random.randrange(0, TOP_K + 1) for _ in range(self.env.apNum)]
