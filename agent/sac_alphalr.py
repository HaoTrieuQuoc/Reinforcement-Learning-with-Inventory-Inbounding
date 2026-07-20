"""Soft Actor-Critic với hệ số entropy alpha được tự động điều chỉnh."""

import copy
import math
import torch
import torch.nn.functional as F
import torch.optim as optim
from agent.actor import Actor
from agent.critic import Critic
import config


class SACAlphaLR:
    """Agent SAC cho không gian hành động liên tục nhiều sản phẩm.

    ``alpha`` là hệ số cân bằng giữa phần thưởng và độ ngẫu nhiên của chính
    sách. Giá trị này được học tự động dựa trên entropy mục tiêu.
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        device='cuda',
        service_projection=False,
    ):
        self.device = device
        self.gamma = 0.99
        self.tau = 0.005
        self.target_entropy = -action_dim
        self.action_dim = action_dim
        self.service_projection = bool(service_projection)
        self.max_action = torch.as_tensor(
            max_action, dtype=torch.float32, device=device
        )
        self.max_capacity = torch.as_tensor(
            config.MAX_CAPACITY, dtype=torch.float32, device=device
        )

        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=3e-4)

    @property
    def alpha(self):
        """Trả về hệ số entropy dương từ tham số log-alpha."""
        return self.log_alpha.exp()

    def select_action(self, state, deterministic=False):
        """Chọn hành động ngẫu nhiên khi huấn luyện hoặc tất định khi đánh giá."""
        if deterministic:
            raw_action = torch.as_tensor(
                self.actor.act(state), dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            state_t = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            return self._project_service_action(state_t, raw_action)[0].cpu().numpy()
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action, _ = self._sample_policy(state_t)
        return action.detach().cpu().numpy()[0]

    def _service_baseline(self, state):
        inventory = state[:, : self.action_dim] * self.max_capacity
        forecast = state[:, self.action_dim : self.action_dim * 2] * 100.0
        deliveries = float(len(config.RETAIL_REPLENISHMENT_DAYS))
        return torch.clamp(
            (
                forecast * config.SERVICE_COVERAGE_FACTOR
                - inventory
            ) / deliveries,
            min=0.0,
        ).minimum(self.max_action)

    def _project_service_action(self, state, raw_action):
        if not self.service_projection:
            return raw_action
        weight = config.SAC_RESIDUAL_POLICY_WEIGHT
        baseline = self._service_baseline(state)
        return baseline * (1.0 - weight) + raw_action * weight

    def _sample_policy(self, state):
        raw_action, log_prob = self.actor.sample(state)
        action = self._project_service_action(state, raw_action)
        if self.service_projection:
            # a = baseline(s)*(1-w) + w*raw_action, so |da/draw| = w^A.
            log_prob = log_prob - self.action_dim * math.log(
                config.SAC_RESIDUAL_POLICY_WEIGHT
            )
        return action, log_prob

    def train(self, replay_buffer, batch_size=256):
        """Thực hiện một bước cập nhật Critic, Actor, alpha và mạng mục tiêu."""
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)
        state = state.to(self.device)
        action = action.to(self.device)
        reward = reward.to(self.device)
        next_state = next_state.to(self.device)
        done = done.to(self.device)

        # Mục tiêu Bellman dùng Q nhỏ hơn để giảm hiện tượng đánh giá quá cao.
        with torch.no_grad():
            next_action, next_log_prob = self._sample_policy(next_state)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward + (1 - done) * self.gamma * (target_q - self.alpha * next_log_prob)

        # 1) Cập nhật hai mạng Critic.
        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # 2) Cập nhật Actor để tăng Q nhưng vẫn duy trì mức entropy phù hợp.
        new_action, log_prob = self._sample_policy(state)
        q1_new, q2_new = self.critic(state, new_action)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha.detach() * log_prob - q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # 3) Tự điều chỉnh alpha theo entropy mục tiêu.
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # 4) Cập nhật mềm mạng Critic mục tiêu để quá trình học ổn định hơn.
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha_loss': alpha_loss.item(),
            'alpha': self.alpha.item(),
        }
