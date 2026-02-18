from env import TOP_K, Env, NOISE_DBM, MAX_POWER_W
import numpy as np
import random

class Policy:
    def __init__(self, env: Env):
        self.env = env

    def get_sinr(self):
        signal_loss = self.env.pathLoss + self.env.shadowing
        infpower = self.env.infPower
        noise_dbm = NOISE_DBM
        apID = self.env.apID
        tx_power_w = MAX_POWER_W

        power_real = tx_power_w
        losses_lin = 10 ** (signal_loss / 10)
        # Convert noise from dBm to Watts
        noise_lin = 10 ** ((noise_dbm - 30) / 10)

        # Signal power from the associated AP assuming constant transmission
        signal = power_real * losses_lin[apID, np.arange(infpower.shape[0])]
        
        # SINR calculation
        SINR = signal / (infpower + noise_lin)
        INR = infpower / noise_lin
        SNR = signal / noise_lin

        return SINR, INR, SNR
    
    def policy(self, observations: list[int]):
        # The action index that corresponds to scheduling the UE with the 
        # maximum Proportional Fair score (rank 1) among the AP's associated UEs.
        ITLINQ_ACTION_INDEX = 0 
        
        # All APs must choose this action to implement the greedy ITLinQ policy
        actions = [ITLINQ_ACTION_INDEX for _ in range(self.env.apNum)]
        
        return actions
