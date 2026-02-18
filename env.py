import torch
import numpy as np
import matplotlib.pyplot as plt
import random
import sys
from comm_utils import *

sys.path.append("..")
sys.path.append("../..")

# --- Constants Based on Paper Table I ---
# Environment Parameters
AREA_SIZE = 100       # 100x100 m^2 area
MAX_UE_SPEED = 1      # 1 m/s
# EPISODE_LENGTH = 200  # T = 200
EPISODE_LENGTH = 2000  # T = 200

# RL Parameters
GAMMA = 0.95          # Reward discount factor
LAMBDA_REWARD = 0.8   # Weight exponent for reward (lambda)
ALPHA_R = 0.01        # Running average parameter for rate (alpha)
TOP_K = 3             # Number of UEs in the observation pool (k)

# Communication Parameters
MAX_POWER_W = 0.01    # Transmit power: 10 dBm = 0.01 Watts
NOISE_DBM = -134      # Noise power in dBm
SHADOWING_STD_DB = 7  # Standard deviation for log-normal shadowing in dB

# Simulation Initialization
MIN_ACC_RATE = 1e-2   # Min rate to avoid division by zero
ALPHA_I = 0.05        # Running average for long-term interference (implementation detail)

class Env():
    def __init__(self, apNum=4, ueNum=24, random_seed=None):
        """
        Initialize the wireless environment based on Section III of the paper.
        """
        self.apNum = apNum
        self.ueNum = ueNum
        
        if random_seed is not None:
            self.set_random_seed(random_seed)

        self.reset()

    def set_random_seed(self, random_seed):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        random.seed(random_seed)
        
    def generate_positions(self):
        """
        Generate positions for APs and UEs according to Table I parameters.
        - Min AP-AP distance: 10m
        - Min AP-UE distance: 1m
        """
        self.appos = APgen(AREA_SIZE, self.apNum, min_dist=10)
        self.uepos = UEgen(self.appos, AREA_SIZE, self.ueNum, min_dist=1)

    def associate_ues_to_aps(self):
        """
        Associate UEs to the AP with the strongest RSRP.
        RSRP is determined by long-term channel effects: path loss and shadowing.
        Corresponds to Section III-A, "User association rule".
        """
        # Calculate long-term loss for association
        dists = getDist(self.appos, self.uepos)
        pathLoss = Pathloss(dists)
        shadowing = log_norm_shadowing(self.apNum, self.ueNum, SHADOWING_STD_DB)
        long_term_loss = pathLoss + shadowing
        
        # Associate UE to AP with the least loss (max RSRP)
        self.apID = np.argmax(long_term_loss, axis=0)
        
        # Create a dictionary mapping each AP to its associated UEs
        self.apUE = {i: np.where(self.apID == i)[0] for i in range(self.apNum)}

        # Ensure every AP has at least one UE when possible (ueNum >= apNum)
        if self.ueNum >= self.apNum:
            empty_aps = {i for i in range(self.apNum) if len(self.apUE[i]) == 0}
            while empty_aps:
                i = empty_aps.pop()
                # Candidate UEs are those from APs that currently have > 1 UEs
                donor_aps = [ap for ap in range(self.apNum) if len(self.apUE[ap]) > 1]
                if not donor_aps:
                    break  # cannot rebalance further
                # Find the UE (from donor APs) closest to AP i
                candidate_ues = np.concatenate([self.apUE[ap] for ap in donor_aps])
                # Distance from AP i to all candidate UEs
                closest_ue_idx = candidate_ues[np.argmin(dists[i, candidate_ues])]
                previous_ap = self.apID[closest_ue_idx]
                # Reassign
                self.apID[closest_ue_idx] = i
                self.apUE[i] = np.append(self.apUE[i], closest_ue_idx)
                self.apUE[previous_ap] = np.setdiff1d(self.apUE[previous_ap], [closest_ue_idx])
                # If previous AP became empty, add it to the set
                if len(self.apUE[previous_ap]) == 0:
                    empty_aps.add(previous_ap)

    def reset(self, random_seed=None):
        """
        Reset the environment to its initial state for a new episode.
        """
        if random_seed is not None:
            self.set_random_seed(random_seed)

        self.time = 0
        self.Done = False

        # Setup topology and channel
        self.generate_positions()
        self.associate_ues_to_aps()
        self.dists = getDist(self.appos, self.uepos)
        self.pathLoss = Pathloss(self.dists)
        
        # Initialize power and rates
        self.power = np.zeros(self.dists.shape) + MAX_POWER_W
        self.accRate = np.zeros((self.ueNum,)) + MIN_ACC_RATE
        self.accumulated_rate = np.zeros_like(self.accRate)

        self.instRate = np.zeros((self.ueNum,))
        self.runningRate = np.zeros((self.ueNum,))

        # Initialize state parameters
        self.update_channel_state()
        self.update_long_term_metrics()
        
        return self.struct_obv()

    def update_channel_state(self):
        """
        Update channel conditions for the current time slot.
        This includes short-term fading and UE movement.
        """
        self.update_ue_positions()
        self.dists = getDist(self.appos, self.uepos)
        self.pathLoss = Pathloss(self.dists)
        self.fading = rayleigh_fading(self.apNum, self.ueNum)
        self.shadowing = log_norm_shadowing(self.apNum, self.ueNum, SHADOWING_STD_DB)
        self.total_loss = self.pathLoss + self.fading + self.shadowing
        
    def update_long_term_metrics(self):
        """
        Initialize or update the long-term metrics used for state representation
        and proportional fairness scheduling.
        """
        # Long term interference and SINR for state observation
        if self.time == 0:
             self.infPower = getInfpower(self.total_loss, self.power, self.apID)
        else:
            inst_infPower = getInfpower(self.total_loss, self.power, self.apID)
            self.infPower = (1 - ALPHA_I) * self.infPower + ALPHA_I * inst_infPower

        self.SINR = getSINR(self.pathLoss + self.shadowing, self.infPower, NOISE_DBM, self.apID, tx_power_w=MAX_POWER_W)
        self.SINRdb = 10 * np.log10(self.SINR)

        self.instRate = getAccRate(self.total_loss, self.power, NOISE_DBM, self.apID)
        self.runningRate += self.instRate

        # Proportional Fairness (PF) metrics
        self.weight = 1 / self.accRate
        self.pf = self.weight * np.log2(1 + self.SINR)

        # For state normalization
        self.max_weight, self.min_weight = (1/MIN_ACC_RATE, 1)
        self.max_SINRdb, self.min_SINRdb = (self.SINRdb.max(), self.SINRdb.min()) if self.time == 0 else (max(self.SINRdb.max(), self.max_SINRdb), min(self.SINRdb.min(), self.min_SINRdb))

        self.normalized_weight = state_normalization(self.weight, self.max_weight, self.min_weight, 20)
        self.normalized_SINR = state_normalization(self.SINRdb, self.max_SINRdb, self.min_SINRdb, 20)

    def update_ue_positions(self):
        """
        Simulate UE movement using a random walk with a "mirror-back" mechanism
        at the boundaries, as described in Section III-A.
        """
        if self.time == 0:
            return
            
        # Generate random steps for each UE, with speed up to MAX_UE_SPEED
        steps = np.random.randn(self.uepos.shape[0], self.uepos.shape[1]) * MAX_UE_SPEED
        
        # Predict new positions
        new_positions = self.uepos + steps
        
        # "Mirror-back" if hitting the borders (0 or AREA_SIZE)
        bounce_back_mask = (new_positions < 0) | (new_positions > AREA_SIZE)
        steps[bounce_back_mask] = -steps[bounce_back_mask]
        
        # Update UE positions
        self.uepos += steps

    def ap_obv(self, apID):
        '''
        Get a single AP's observation, based on the top-k UEs.
        Corresponds to Section IV-A, "Observation".
        '''
        ue_indices = self.apUE[apID]
        
        # Sort associated UEs by their PF score in descending order
        sorted_indices = ue_indices[np.argsort(self.pf[ue_indices])[::-1]]
        
        # Select the top K UEs
        top_k_indices = sorted_indices[:TOP_K]

        # Prepare observation vectors, padding if not enough UEs
        obs_weights = np.zeros((TOP_K,))
        # SINR observation is normalized to [0, 1]; pad with 0 for missing entries
        obs_sinr = np.zeros((TOP_K,))

        obs_weights[:len(top_k_indices)] = self.normalized_weight[top_k_indices]
        obs_sinr[:len(top_k_indices)] = self.normalized_SINR[top_k_indices]

        return np.concatenate([obs_weights, obs_sinr])

    def struct_obv(self):
        '''
        Get the structured observation of all APs for the RL agent.
        '''
        struct_ob = [torch.tensor(self.ap_obv(i), dtype=torch.float32) for i in range(self.apNum)]
        return torch.cat(struct_ob)

    def step(self, actions):
        """
        Simulate one time step in the environment.
        """
        # 1. Apply actions to set power for scheduled UEs
        self.power *= 0 # Reset all power to 0
        scheduled_ues = self.apply_actions(actions)
        
        # 2. Update channel and calculate instantaneous rate and reward
        self.update_channel_state()
        instRate = getAccRate(self.total_loss, self.power, NOISE_DBM, self.apID)
        reward = self.calculate_reward(scheduled_ues, instRate)
        
        # 3. Update long-term rates for PF scheduling
        self.accRate = (1 - ALPHA_R) * self.accRate + ALPHA_R * instRate
        self.accumulated_rate += instRate

        # 4. Update long-term metrics for the next state's observation
        self.update_long_term_metrics()
        
        # 5. Advance time
        self.time += 1
        if self.time >= EPISODE_LENGTH:
            self.Done = True
        
        return self.struct_obv(), torch.tensor(reward, dtype=torch.float32), self.Done

    def apply_actions(self, actions):
        """
        Translate agent actions into power allocations.
        """
        scheduled_ues = []
        for i, action in enumerate(actions):
            ue_to_schedule = self.ap_action(i, action)
            if ue_to_schedule is not None:
                scheduled_ues.append(ue_to_schedule)
        return scheduled_ues

    def ap_action(self, apID, action_idx):
        '''
        An AP takes an action. Action space is {0, 1, ..., k}.
        - Action 0 to k-1: Serve the corresponding UE from the top-k PF list.
        - Action k: Turn off the AP.
        '''
        ue_indices = self.apUE[apID]
        if len(ue_indices) == 0:
            return None # No UEs to serve
            
        sorted_indices = ue_indices[np.argsort(self.pf[ue_indices])[::-1]]

        if action_idx < TOP_K and action_idx < len(sorted_indices):
            # This is a valid action to schedule a user
            ue_to_schedule = sorted_indices[action_idx]
            self.power[apID, ue_to_schedule] = MAX_POWER_W
            return ue_to_schedule
        else:
            # Action is TOP_K (or invalid), so turn off AP
            self.power[apID, :] = 0
            return None

    def calculate_reward(self, ues, instRate):
        '''
        Calculate reward based on Equation (10) from the paper.
        r(t) = sum(w_j(t)^lambda * C_j(t))
        '''
        reward = 0
        active_ues = [ue for ue in ues if ue is not None]
        if not active_ues:
            # Penalize if no UEs are scheduled
            return -np.max(self.pf) 
            
        for ue in active_ues:
            reward += (self.weight[ue] ** LAMBDA_REWARD) * instRate[ue]
            
        self.reward = reward
        return reward
