from env import *
import d3rlpy
from d3rlpy.dataset import ReplayBuffer
from rl_utils import R_score
import matplotlib.pyplot as plt

R_scores = []
std_R_scores = []

env = Env(random_seed=300)

sac = d3rlpy.algos.SACConfig().create()
sac.create_impl(env.struct_obv().shape, env.apNum)

buffer = d3rlpy.dataset.FIFOBuffer(limit=1_000_000)
transition_picker = d3rlpy.dataset.BasicTransitionPicker() # TransitionPicker component
trajectory_slicer = d3rlpy.dataset.BasicTrajectorySlicer() # TrajectorySlicer component
writer_preprocessor = d3rlpy.dataset.BasicWriterPreprocess() # WriterPreprocess component
replay_buffer = ReplayBuffer(
    buffer=buffer,
    transition_picker=transition_picker,
    trajectory_slicer=trajectory_slicer,
    writer_preprocessor=writer_preprocessor,
    observation_signature=d3rlpy.dataset.components.Signature((np.float32, ), env.struct_obv().shape),
    action_signature=d3rlpy.dataset.components.Signature((np.float32, ), (env.apNum, )),
    reward_signature=d3rlpy.dataset.components.Signature((np.float32, ), (1, )),
    action_space=d3rlpy.ActionSpace.CONTINUOUS,
    action_size=env.apNum
)

eval_ue_nums = [random.randint(10, 24) for _ in range(10)]

for epoch in range(350):
    for j in range(14):
        env = Env(random_seed=300 + epoch * j)
        observations, done = env.struct_obv(), False

        while not done:
            action = sac.sample_action(np.array(observations[np.newaxis, ...]))[0]
            discrete_action = np.clip(np.round(action), 0, TOP_K).astype(int) # take int, not float action and make sure it's in the action space
            next_obs, reward, done = env.step(discrete_action)

            replay_buffer.append(observations, action, reward)
            if replay_buffer.transition_count > sac.batch_size:
                loss = sac.update(replay_buffer.sample_transition_batch(sac.batch_size))
            observations = next_obs
        replay_buffer.clip_episode(done)
    
    eval_scores = []
    for test_seed in range(10):
        eval_env = Env(random_seed=300 + test_seed, ueNum=eval_ue_nums[test_seed])
        done = False
        obs = eval_env.struct_obv()
        while not done:
            action = sac.predict(np.array(obs[np.newaxis, ...]))[0]
            discrete_action = np.clip(np.round(action), 0, TOP_K).astype(int)
            obs, reward, done = eval_env.step(discrete_action)
        eval_scores.append(R_score(eval_env))
    R_scores.append(np.mean(eval_scores))
    std_R_scores.append(np.std(eval_scores))
    print(f"Epoch {epoch}: R_score = {R_scores[-1]} ± {std_R_scores[-1]}")

R_scores = np.array(R_scores)
std_R_scores = np.array(std_R_scores)

np.savetxt("plots/mean_R_scores_sac.txt", R_scores)
np.savetxt("plots/std_R_scores_sac.txt", std_R_scores)

print(f"Final R_score: {R_scores[-1]}")
plt.plot(R_scores)
plt.fill_between(range(len(R_scores)), R_scores - std_R_scores, R_scores + std_R_scores, alpha=0.2)
plt.xlabel('Epoch')
plt.ylabel('R_score')
plt.title(f'R_score over time for SAC (n={len(R_scores)})')
plt.show()
