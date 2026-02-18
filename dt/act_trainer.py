import numpy as np
import torch

from dt.trainer import Trainer


class ActTrainer(Trainer):

    def train_step(self):
        # states, actions, rewards, dones, rtg, _, attention_mask = self.get_batch(self.batch_size)
        states, actions, rewards, rtg, _, attention_mask = self.get_batch(self.batch_size)
        state_target, action_target, reward_target = torch.clone(states), torch.clone(actions), torch.clone(rewards)

        timesteps = [torch.arange(states.shape[1], device=states.device).unsqueeze(0).expand(states.shape[0], -1)]
        timesteps = torch.cat(timesteps, dim=0)
        state_preds, action_preds, reward_preds = self.model.forward(
            states, actions, rewards, rtg, timesteps, attention_mask=attention_mask,
        )

        act_dim = action_preds.shape[2]
        action_preds = action_preds.reshape(-1, act_dim)
        # print(action_preds)
        # print(action_target)
        action_target = action_target.reshape(-1, act_dim)

        loss = self.loss_fn(
            state_preds, action_preds, reward_preds,
            state_target, action_target, reward_target,
        )
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.detach().cpu().item()
