from env import Env
import numpy as np

def sum_rate(env: Env):
    return sum(env.runningRate / env.time)

def five_percentile_rate(env: Env):
    return np.percentile(env.runningRate / env.time, 5)

def R_score(env: Env):
    mu = 1 / env.ueNum
    nu = 3
    return mu * sum_rate(env) + nu * five_percentile_rate(env)
