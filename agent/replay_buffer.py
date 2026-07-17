# agent/replay_buffer.py

"""Bộ nhớ kinh nghiệm dạng vòng cho các thuật toán học tăng cường off-policy."""

import numpy as np
import torch


class ReplayBuffer:
    """Lưu các chuyển tiếp ``(s, a, r, s', done)`` và lấy mẫu ngẫu nhiên."""

    def __init__(
            self,
            state_dim,
            action_dim,
            capacity=1_000_000):

        self.capacity = capacity
        # ptr trỏ đến vị trí sẽ ghi tiếp theo; dữ liệu cũ bị ghi đè khi đầy.
        self.ptr = 0
        self.size = 0

        self.states = np.zeros(
            (capacity, state_dim),
            dtype=np.float32
        )

        self.actions = np.zeros(
            (capacity, action_dim),
            dtype=np.float32
        )

        self.rewards = np.zeros(
            (capacity, 1),
            dtype=np.float32
        )

        self.next_states = np.zeros(
            (capacity, state_dim),
            dtype=np.float32
        )

        self.dones = np.zeros(
            (capacity, 1),
            dtype=np.float32
        )

    def add(
            self,
            state,
            action,
            reward,
            next_state,
            done):
        """Thêm một chuyển tiếp vào bộ nhớ."""

        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(
            self.size + 1,
            self.capacity
        )

    def sample(self, batch_size):
        """Lấy một mini-batch và chuyển trực tiếp sang tensor float32."""

        if self.size == 0:
            raise ValueError("Không thể lấy mẫu khi replay buffer đang rỗng.")

        idx = np.random.randint(
            0,
            self.size,
            size=batch_size
        )

        return (
            torch.FloatTensor(self.states[idx]),
            torch.FloatTensor(self.actions[idx]),
            torch.FloatTensor(self.rewards[idx]),
            torch.FloatTensor(self.next_states[idx]),
            torch.FloatTensor(self.dones[idx])
        )

    def __len__(self):
        """Trả về số chuyển tiếp hiện có trong bộ nhớ."""
        return self.size
