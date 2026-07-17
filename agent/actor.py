"""Mạng Actor của thuật toán Soft Actor-Critic (SAC).

Actor nhận trạng thái kho và sinh lượng đặt hàng liên tục cho từng sản phẩm.
Đầu ra được giới hạn về ``[0, max_action]`` để luôn phù hợp với ràng buộc
đặt hàng của môi trường.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MAX = 2
LOG_STD_MIN = -20


class Actor(nn.Module):
    """Chính sách Gaussian có chặn bằng hàm tanh."""

    def __init__(
            self,
            state_dim,
            action_dim,
            max_action):

        super().__init__()

        # Buffer đi cùng model khi chuyển CPU/GPU nhưng không được tối ưu.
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
        """Trả về trung bình và log độ lệch chuẩn của phân phối hành động."""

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
        """Lấy mẫu hành động và log-xác suất bằng reparameterization trick."""

        mean, log_std = self.forward(state)

        std = log_std.exp()

        normal = torch.distributions.Normal(
            mean,
            std
        )

        # rsample giữ đường truyền gradient từ hành động về Actor.
        z = normal.rsample()

        action = torch.tanh(z)

        log_prob = normal.log_prob(z)

        # Hiệu chỉnh log-xác suất theo Jacobian của phép biến đổi tanh.
        log_prob -= torch.log(
            1 - action.pow(2) + 1e-6
        )

        log_prob = log_prob.sum(
            dim=1,
            keepdim=True
        )

        # Chuyển miền [-1, 1] sang lượng đặt hàng [0, max_action].
        action_scaled = (
            (action + 1) / 2
        ) * self.max_action

        return (
            action_scaled,
            log_prob
        )

    def act(self, state):
        """Sinh hành động tất định từ trung bình, dùng khi đánh giá mô hình."""

        device = next(self.parameters()).device
        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        with torch.no_grad():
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
