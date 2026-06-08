# agent/sac_alphalr.py

import copy

import torch
import torch.nn.functional as F
import torch.optim as optim

from agent.actor import Actor
from agent.critic import Critic


class SACAlphaLR:

    def __init__(
            self,
            state_dim,
            action_dim,
            max_action,
            device="cuda"):

        self.device = device

        self.gamma = 0.99
        self.tau = 0.005

        self.target_entropy = -action_dim

        self.actor = Actor(
            state_dim,
            action_dim,
            max_action
        ).to(device)

        self.critic = Critic(
            state_dim,
            action_dim
        ).to(device)

        self.critic_target = copy.deepcopy(
            self.critic
        )

        actor_lr = 3e-4
        critic_lr = 3e-4
        alpha_lr = 3e-4

        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=actor_lr
        )

        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=critic_lr
        )

        self.log_alpha = torch.zeros(
            1,
            requires_grad=True,
            device=device
        )

        self.alpha_optimizer = optim.Adam(
            [self.log_alpha],
            lr=alpha_lr
        )

    @property
    def alpha(self):

        return self.log_alpha.exp()

    def select_action(self, state):

        return self.actor.act(state)

    def train(
            self,
            replay_buffer,
            batch_size=256):

        state,\
        action,\
        reward,\
        next_state,\
        done = replay_buffer.sample(
            batch_size
        )

        state = state.to(self.device)
        action = action.to(self.device)
        reward = reward.to(self.device)
        next_state = next_state.to(self.device)
        done = done.to(self.device)

        with torch.no_grad():

            next_action,\
            next_log_prob = \
                self.actor.sample(
                    next_state
                )

            target_q1,\
            target_q2 = \
                self.critic_target(
                    next_state,
                    next_action
                )

            target_q = torch.min(
                target_q1,
                target_q2
            )

            target_q = (
                reward
                + (1 - done)
                * self.gamma
                * (
                    target_q
                    - self.alpha
                    * next_log_prob
                )
            )

        current_q1,\
        current_q2 = self.critic(
            state,
            action
        )

        critic_loss = (
            F.mse_loss(
                current_q1,
                target_q
            )
            +
            F.mse_loss(
                current_q2,
                target_q
            )
        )

        self.critic_optimizer.zero_grad()

        critic_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(),
            1.0
        )

        self.critic_optimizer.step()

        new_action,\
        log_prob = self.actor.sample(
            state
        )

        q1_new,\
        q2_new = self.critic(
            state,
            new_action
        )

        q_new = torch.min(
            q1_new,
            q2_new
        )

        actor_loss = (
            self.alpha.detach()
            * log_prob
            - q_new
        ).mean()

        self.actor_optimizer.zero_grad()

        actor_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(),
            1.0
        )

        self.actor_optimizer.step()

        alpha_loss = -(
            self.log_alpha
            *
            (
                log_prob.detach()
                + self.target_entropy
            )
        ).mean()

        self.alpha_optimizer.zero_grad()

        alpha_loss.backward()

        self.alpha_optimizer.step()

        for param,\
            target_param in zip(
                self.critic.parameters(),
                self.critic_target.parameters()
        ):

            target_param.data.copy_(
                self.tau
                * param.data
                +
                (1 - self.tau)
                * target_param.data
            )

        return {
            "critic_loss":
                critic_loss.item(),
            "actor_loss":
                actor_loss.item(),
            "alpha_loss":
                alpha_loss.item(),
            "alpha":
                self.alpha.item()
        }
