import numpy as np
import matplotlib.pyplot as plt

for algo in ['iql', 'sac', 'dt']:
    mean_R_scores = np.loadtxt(f"plots/mean_R_scores_{algo}.txt")
    std_R_scores = np.loadtxt(f"plots/std_R_scores_{algo}.txt")
    
    print(f"Final R_score for {algo.upper()}: {mean_R_scores[-1]}")

    plt.plot(mean_R_scores, label=algo.upper())
    plt.fill_between(range(len(mean_R_scores)), mean_R_scores - std_R_scores, mean_R_scores + std_R_scores, alpha=0.2)
    plt.xlabel('Time step')
    plt.ylabel('R_score')
    plt.title(f'R_score over time')

# create horizontal line for rule-based policies
for algo in ['itlinq', 'random']:
    mean_R_scores = np.loadtxt(f"plots/mean_R_scores_{algo}.txt")
    final_score = mean_R_scores[-1]
    plt.axhline(y=final_score, linestyle='--', label=f'{algo.upper()} Final R_score')

plt.legend()
plt.show()
