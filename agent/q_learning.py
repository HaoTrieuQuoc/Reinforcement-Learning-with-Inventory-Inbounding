"""Q-learning cho bài toán quyết định lượng nhập hàng theo tuần.

Mỗi sản phẩm có một bảng Q riêng với trạng thái rời rạc gồm mức tồn kho và
mức dự báo nhu cầu. Hành động là các mức nhập hàng cố định, không vượt quá
giới hạn ``MAX_ORDER`` của từng sản phẩm.
"""
import numpy as np
from config import MAX_ORDER, MAX_CAPACITY

# Các mức hành động khả thi theo đặc tính và giới hạn của từng sản phẩm.
ACTION_VALS = {
    0: [0, 5, 10, 15, 20, 30, 40, 50],       # iPhone  MAX=50
    1: [0, 5, 10, 15, 20, 30, 35],            # iPad    MAX=35
    2: [0, 5, 10, 15, 20],                     # MacBook MAX=20
    3: [0, 5, 10, 15, 20, 30, 35],            # Watch   MAX=35
    4: [0, 10, 20, 30, 40, 50, 60, 80, 100],  # AirPods MAX=100
}

# Ngưỡng rời rạc hóa dự báo theo khoảng nhu cầu tuần của từng sản phẩm.
FC_EDGES = {
    0: np.array([0, 7, 15, 25, 35, 50, 70, 100, 140, 200, 300],   dtype=np.float32),   # iPhone (~42/wk)
    1: np.array([0, 5, 10, 18, 28, 40, 60, 80, 110, 160, 250],   dtype=np.float32),   # iPad  (~28/wk)
    2: np.array([0, 3, 7, 12, 18, 25, 35, 50, 70, 100, 150],     dtype=np.float32),   # MacBook (~14/wk)
    3: np.array([0, 5, 10, 18, 28, 40, 60, 80, 110, 160, 250],   dtype=np.float32),   # Watch (~28/wk)
    4: np.array([0, 10, 25, 40, 60, 80, 110, 150, 200, 280, 400], dtype=np.float32),   # AirPods (~70/wk)
}

# Ngưỡng rời rạc hóa tồn kho dùng chung cho năm sản phẩm.
INV_EDGES = np.array([0, 3, 6, 10, 15, 20, 28, 38, 50, 65, 80, 100, 120, 140, 170], dtype=np.float32)
N_INV = len(INV_EDGES) - 1  # 14
N_FC = 10  # forecast buckets (indices 0-9)

def _disc(val, edges):
    """Ánh xạ một giá trị liên tục vào chỉ số khoảng hợp lệ."""
    idx = int(np.searchsorted(edges, val, side="right")) - 1
    return max(0, min(idx, len(edges) - 2))


class QLearningAgent:
    """Agent Q-learning với chính sách khám phá epsilon-greedy."""

    def __init__(self, lr=0.1, gamma=0.99, eps=0.3, eps_decay=0.995, eps_min=0.01):
        self.lr = lr
        self.gamma = gamma
        self.eps = eps
        self.eps_decay = eps_decay
        self.eps_min = eps_min
        # Q-table: one per product, shape (N_INV, N_FC, n_actions)
        self.Q = []
        for p in range(5):
            na = len(ACTION_VALS[p])
            self.Q.append(np.zeros((N_INV, N_FC, na)))

    def _act_bin(self, q, inv_b, fc_b, train):
        """Chọn chỉ số hành động ngẫu nhiên hoặc hành động có Q lớn nhất."""
        if train and np.random.rand() < self.eps:
            return np.random.randint(q.shape[2])
        return int(np.argmax(q[inv_b, fc_b]))

    def act(self, state, train=True):
        """Trả về lượng nhập của năm sản phẩm từ tồn kho và dự báo."""
        inv = np.clip(state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        fc = state[5:10] * 100.0  # Khôi phục dự báo từ trạng thái chuẩn hóa.
        order = np.zeros(5)
        for p in range(5):
            ib = _disc(inv[p], INV_EDGES)
            fb = _disc(fc[p], FC_EDGES[p])
            ab = self._act_bin(self.Q[p], ib, fb, train)
            acts = ACTION_VALS[p]
            order[p] = min(acts[ab], MAX_ORDER[p]) if ab < len(acts) else MAX_ORDER[p]
        return order

    def train_step(self, state, action, reward, next_state, done, per_product_reward=None):
        """Cập nhật bảng Q theo mục tiêu TD off-policy.

        ``per_product_reward`` (length-5, from ``info["per_product_reward"]``)
        is each product's own reward contribution — used instead of an even
        five-way split of the scalar ``reward``, so a product's Q-table only
        learns from what that product actually earned/cost. Falls back to
        ``reward / 5`` when not provided, for callers outside the weekly
        margin-per-m² reward (e.g. other envs/tests still passing a bare
        scalar reward).
        """
        inv = np.clip(state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        n_inv = np.clip(next_state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        fc = state[5:10] * 100.0
        n_fc = next_state[5:10] * 100.0
        for p in range(5):
            ib = _disc(inv[p], INV_EDGES)
            fb = _disc(fc[p], FC_EDGES[p])
            # Tìm mức hành động rời rạc gần nhất với hành động đã thực hiện.
            acts = np.array(ACTION_VALS[p])
            ab = np.argmin(np.abs(acts - max(0, min(action[p], MAX_ORDER[p]))))
            # Rời rạc hóa trạng thái kế tiếp.
            nib = _disc(n_inv[p], INV_EDGES)
            nfb = _disc(n_fc[p], FC_EDGES[p])
            best_next = np.max(self.Q[p][nib, nfb])
            product_reward = reward / 5 if per_product_reward is None else per_product_reward[p]
            td_target = product_reward + (0 if done else self.gamma * best_next)
            self.Q[p][ib, fb, ab] += self.lr * (td_target - self.Q[p][ib, fb, ab])

    def on_ep_end(self):
        """Giảm dần xác suất khám phá sau mỗi episode."""
        self.eps = max(self.eps * self.eps_decay, self.eps_min)

    def train_episode(self, env, episodes=100):
        """Huấn luyện nhiều episode và trả về chi phí episode tốt nhất."""
        best_cost = float("inf")
        for ep in range(episodes):
            state = env.reset()
            done = False
            ep_cost = 0
            while not done:
                action = self.act(state, train=True)
                ns, r, done, info = env.step(action)
                self.train_step(state, action, r, ns, done, info.get("per_product_reward"))
                state = ns
                ep_cost += info["total_cost"]
            self.on_ep_end()
            if ep_cost < best_cost:
                best_cost = ep_cost
        self.eps = 0.01
        return best_cost
