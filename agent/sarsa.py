"""SARSA on-policy cho bài toán nhập hàng theo tuần.

Agent dùng cùng cách biểu diễn trạng thái với Q-learning nhưng mục tiêu TD
dựa trên hành động kế tiếp thực sự được chọn bởi chính sách epsilon-greedy.
"""
import numpy as np
from config import MAX_ORDER, MAX_CAPACITY
from agent.q_learning import QLearningAgent, ACTION_VALS, FC_EDGES, INV_EDGES, _disc


def _find_ab(p, action_val):
    """Tìm chỉ số mức hành động gần nhất của sản phẩm ``p``."""
    acts = np.array(ACTION_VALS[p])
    return int(np.argmin(np.abs(acts - max(0, min(action_val, MAX_ORDER[p])))))


class SARSAAgent(QLearningAgent):
    """Biến thể on-policy kế thừa cấu trúc bảng Q từ QLearningAgent."""

    def __init__(self, lr=0.1, gamma=0.99, eps=0.3, eps_decay=0.995, eps_min=0.01):
        super().__init__(lr, gamma, eps, eps_decay, eps_min)

    def train_step(self, state, action, reward, next_state, done, next_action, per_product_reward=None):
        """Cập nhật Q(s, a) bằng Q(s', a') theo chính sách hiện tại.

        ``per_product_reward`` (length-5, from ``info["per_product_reward"]``)
        replaces the even ``reward / 5`` split — see
        ``QLearningAgent.train_step`` for the same reasoning; falls back to
        the even split when not provided.
        """
        inv = np.clip(state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        n_inv = np.clip(next_state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        fc = state[5:10] * 100.0
        n_fc = next_state[5:10] * 100.0
        for p in range(5):
            ib = _disc(inv[p], INV_EDGES)
            fb = _disc(fc[p], FC_EDGES[p])
            ab = _find_ab(p, action[p])
            nib = _disc(n_inv[p], INV_EDGES)
            nfb = _disc(n_fc[p], FC_EDGES[p])
            nab = _find_ab(p, next_action[p])
            q_next = self.Q[p][nib, nfb, nab]
            product_reward = reward / 5 if per_product_reward is None else per_product_reward[p]
            td_target = product_reward + (0 if done else self.gamma * q_next)
            self.Q[p][ib, fb, ab] += self.lr * (td_target - self.Q[p][ib, fb, ab])

    def train_episode(self, env, episodes=100):
        """Huấn luyện nhiều episode và trả về chi phí episode tốt nhất."""
        best_cost = float("inf")
        for ep in range(episodes):
            state = env.reset()
            done = False
            ep_cost = 0
            action = self.act(state, train=True)
            while not done:
                ns, r, done, info = env.step(action)
                next_action = self.act(ns, train=True)
                self.train_step(state, action, r, ns, done, next_action, info.get("per_product_reward"))
                state, action = ns, next_action
                ep_cost += info["total_cost"]
            self.on_ep_end()
            if ep_cost < best_cost:
                best_cost = ep_cost
        self.eps = 0.01
        return best_cost
