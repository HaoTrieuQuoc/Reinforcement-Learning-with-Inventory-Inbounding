"""Mạng Critic kép dùng để ước lượng giá trị hành động trong SAC."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """Ước lượng một giá trị Q(s, a) từ trạng thái và hành động."""

    def __init__(
            self,
            state_dim,
            action_dim):

        super().__init__()

        self.fc1 = nn.Linear(
            state_dim + action_dim,
            256
        )

        self.fc2 = nn.Linear(
            256,
            256
        )

        self.fc3 = nn.Linear(
            256,
            1
        )

    def forward(
            self,
            state,
            action):
        """Ghép trạng thái với hành động rồi tính giá trị Q."""

        x = torch.cat(
            [state, action],
            dim=1
        )

        x = F.relu(
            self.fc1(x)
        )

        x = F.relu(
            self.fc2(x)
        )

        return self.fc3(x)


class Critic(nn.Module):
    """Hai mạng Q độc lập giúp hạn chế sai lệch ước lượng quá cao."""

    def __init__(
            self,
            state_dim,
            action_dim):

        super().__init__()

        self.q1 = QNetwork(
            state_dim,
            action_dim
        )

        self.q2 = QNetwork(
            state_dim,
            action_dim
        )

    def forward(
            self,
            state,
            action):
        """Trả về đồng thời Q1(s, a) và Q2(s, a)."""

        q1 = self.q1(
            state,
            action
        )

        q2 = self.q2(
            state,
            action
        )

        return q1, q2

    def q1_forward(
            self,
            state,
            action):
        """Chỉ tính Q1; hữu ích khi đánh giá hoặc theo dõi mô hình."""

        return self.q1(
            state,
            action
        )
