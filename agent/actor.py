# agent/actor.py

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MAX = 2
LOG_STD_MIN = -20


class Actor(nn.Module):

    def __init__(
            self,
            state_dim,
            action_dim,
            max_action):

        super().__init__()

        self.register_buffer(
            "max_action",
            torch.FloatTensor(max_action)
        )

        self.fc1 = nn.Linear(
            state_dim,
            256
        )

        self.fc2 = nn.Linear(
            256,
            256
        )

        self.mean = nn.Linear(
            256,
            action_dim
        )

        self.log_std = nn.Linear(
            256,
            action_dim
        )

    def forward(self, state):

        x = F.relu(
            self.fc1(state)
        )

        x = F.relu(
            self.fc2(x)
        )

        mean = self.mean(x)

        log_std = self.log_std(x)

        log_std = torch.clamp(
            log_std,
            LOG_STD_MIN,
            LOG_STD_MAX
        )

        return mean, log_std

    def sample(self, state):

        mean, log_std = self.forward(state)

        std = log_std.exp()

        normal = torch.distributions.Normal(
            mean,
            std
        )

        z = normal.rsample()

        action = torch.tanh(z)

        log_prob = normal.log_prob(z)

        log_prob -= torch.log(
            1 - action.pow(2) + 1e-6
        )

        log_prob = log_prob.sum(
            dim=1,
            keepdim=True
        )

        action_scaled = (
            (action + 1) / 2
        ) * self.max_action

        return (
            action_scaled,
            log_prob
        )

    def act(self, state):

        state = torch.FloatTensor(
            state
        ).unsqueeze(0)

        mean, _ = self.forward(state)

        action = torch.tanh(mean)

        action = (
            (action + 1) / 2
        ) * self.max_action

        return (
            action
            .detach()
            .cpu()
            .numpy()[0]
        )
