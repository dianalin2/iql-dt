import numpy as np
import math
import random
import matplotlib.pyplot as plt
import copy

def getDist(appos, uepos):
    """
    Calculate the Euclidean distance between AP positions and UE positions.
    """
    # Using broadcasting to compute distances efficiently
    diff = appos[:, np.newaxis] - uepos
    dists = np.sqrt(np.sum(diff**2, axis=2))
    return dists

def getAccRate(losses, power, noise_dbm, apID):
    """
    Calculate the achievable instantaneous rate for each UE based on Shannon capacity.
    Corresponds to Equation (3) in the paper.
    C_j(t) = log2(1 + SINR_j(t))
    """
    # Convert logarithmic loss and noise to linear scale
    losses_lin = 10 ** (losses / 10)
    # Convert noise from dBm to Watts
    noise_lin = 10 ** ((noise_dbm - 30) / 10)
    
    # Calculate received power from all APs to all UEs
    power_rec = losses_lin * power

    # Signal power is the received power from the associated AP
    power_sig = power_rec[apID, np.arange(losses.shape[1])]
    
    # Interference is the sum of power from all other APs
    power_inf_noise = np.sum(power_rec, axis=0) - power_sig + noise_lin
    
    # Calculate instantaneous rate in bits/s/Hz
    acc_rate = np.log2(1 + power_sig / power_inf_noise)

    return acc_rate

def getRecPower(losses, power):
    '''
    Compute the received power at each UE from all APs.
    '''
    losses_lin = 10 ** (losses / 10)
    power_rec = losses_lin * power
    return power_rec

def getInfpower(losses, power, apID):
    """
    Calculate the total interference power for each UE.
    """
    losses_lin = 10 ** (losses / 10)
    power_rec = losses_lin * power

    # Signal power from the associated AP
    power_sig = power_rec[apID, np.arange(losses.shape[1])]
    
    # Interference is the sum of all received power minus the signal power
    infpower = np.sum(power_rec, axis=0) - power_sig

    return infpower

def getSINR(signal_loss, infpower, noise_dbm, apID, tx_power_w=0.01):
    """
    Calculate the long-term Signal-to-Interference-plus-Noise Ratio (SINR).
    This is used for the state representation in the RL agent's observation,
    not for the instantaneous reward calculation. It uses a fixed transmit
    power as it represents a long-term channel quality indicator.
    """
    # Transmit power used for long-term indicator (Watts)
    power_real = tx_power_w
    losses_lin = 10 ** (signal_loss / 10)
    # Convert noise from dBm to Watts
    noise_lin = 10 ** ((noise_dbm - 30) / 10)

    # Signal power from the associated AP assuming constant transmission
    signal = power_real * losses_lin[apID, np.arange(infpower.shape[0])]
    
    # SINR calculation
    SINR = signal / (infpower + noise_lin)

    return SINR

def APgen(area_range, apnum, min_dist, paint=False):
    '''
    Generate APs randomly in the square area.
    Ensures a minimum distance between any two APs as per paper's methodology.
    '''
    pos = np.zeros((apnum, 2))
    for i in range(apnum):
        while True:
            # Generate a random position
            xpos = random.random() * area_range
            ypos = random.random() * area_range
            
            # Check if the new AP is far enough from all existing APs
            if i == 0 or np.all(np.sqrt(np.sum((pos[:i] - np.array([xpos, ypos]))**2, axis=1)) > min_dist):
                pos[i, 0] = xpos
                pos[i, 1] = ypos
                break
    if paint:
        plt.scatter(pos[:,0],pos[:,1])
        plt.xlim([0,area_range])
        plt.ylim([0,area_range])
        plt.show()
    return pos

def UEgen(appos, area_range, uenum, min_dist, paint=False):
    '''
    Generate UEs randomly in the square area.
    Ensures a minimum distance from any AP as per paper's methodology.
    '''
    uepos = np.zeros((uenum, 2))
    for i in range(uenum):
        while True:
            xpos = random.random() * area_range
            ypos = random.random() * area_range

            # Check if the UE is far enough from all APs
            if np.all(np.sqrt(np.sum((appos - np.array([xpos, ypos]))**2, axis=1)) > min_dist):
                uepos[i, 0] = xpos
                uepos[i, 1] = ypos
                break
    if paint:
        cm = np.linspace(0, appos.shape[0] - 1, appos.shape[0])
        dists = getDist(appos, uepos)
        apID = np.argmin(dists, 0)

        plt.figure()
        plt.set_cmap("RdBu_r")
        plt.scatter(appos[:,0], appos[:,1], s=100, marker="x", c=cm)
        plt.scatter(uepos[:,0], uepos[:,1], marker="o", c=apID)
        plt.xlim([0, area_range])
        plt.ylim([0, area_range])
        plt.show()
    return uepos

def Pathloss(dists):
    '''
    Calculate path loss using the 3GPP indoor model from Section III-A, Eq. (1).
    PL = 15.3 + 37.6*log10(d) + L_ow
    L_ow = 10 dB
    '''
    # Ensure distance is not zero to avoid log(0)
    dists = np.maximum(dists, 1e-9)
    loss = 15.3 + 37.6 * np.log10(dists) + 10
    return -loss # Return as a negative value to represent loss

def log_norm_shadowing(xdim, ydim, shadowing_std_db):
    """
    Generate log-normal shadowing effect with a given standard deviation.
    As per Section III-A, the std is 7 dB.
    """
    shadowing = np.random.randn(xdim, ydim) * shadowing_std_db
    return shadowing

def rayleigh_fading(x_dim, y_dim):
    '''
    Simulate Rayleigh fading using the 'Sum of Sinusoids' method.
    This captures the short-term channel randomness mentioned in Section III-A.
    '''
    # Using a simplified model for simulation efficiency
    real_part = (np.random.randn(x_dim, y_dim)) * (1/np.sqrt(2))
    imag_part = (np.random.randn(x_dim, y_dim)) * (1/np.sqrt(2))
    z_mag = np.abs(real_part + 1j*imag_part)
    z_mag_dB = 20 * np.log10(z_mag)
    return z_mag_dB

def state_normalization(states, state_max, state_min, Q):
    """
    Normalize states to the [0, 1] range for the RL agent's observation.
    Parameter Q is unused and kept for API compatibility.
    """
    # Avoid division by zero if max and min are the same
    diff = state_max - state_min
    if diff == 0:
        return np.zeros_like(states)
        
    normalized_states = (states - state_min) / diff
    # Clip values to be between 0 and 1
    normalized_states = np.clip(normalized_states, 0, 1)

    return normalized_states
