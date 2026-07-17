"""
Q-learning agent for weekly retail inventory ordering.
State per product: (inventory_bucket, forecast_bucket) → Q(s,a)
Forecast gives awareness of upcoming demand (holidays etc).
Actions are fixed discrete levels per product, capped by MAX_ORDER.
"""
import numpy as np
from config import MAX_ORDER, MAX_CAPACITY

# Per-product action levels (from user suggestion, capped by MAX_ORDER)
# User suggested: 0, 10, 30, 50, 70, 100, 120, 150
# Capped per product:
ACTION_VALS = {
    0: [0, 5, 10, 15, 20, 30, 40, 50],       # iPhone  MAX=50
    1: [0, 5, 10, 15, 20, 30, 35],            # iPad    MAX=35
    2: [0, 5, 10, 15, 20],                     # MacBook MAX=20
    3: [0, 5, 10, 15, 20, 30, 35],            # Watch   MAX=35
    4: [0, 10, 20, 30, 40, 50, 60, 80, 100],  # AirPods MAX=100
}

# Per-product forecast edges (based on weekly demand ranges)
# Weekly demand avg: iPhone=105, iPad=56, MacBook=28, Watch=49, AirPods=140
FC_EDGES = {
    0: np.array([0, 7, 15, 25, 35, 50, 70, 100, 140, 200, 300],   dtype=np.float32),   # iPhone (~42/wk)
    1: np.array([0, 5, 10, 18, 28, 40, 60, 80, 110, 160, 250],   dtype=np.float32),   # iPad  (~28/wk)
    2: np.array([0, 3, 7, 12, 18, 25, 35, 50, 70, 100, 150],     dtype=np.float32),   # MacBook (~14/wk)
    3: np.array([0, 5, 10, 18, 28, 40, 60, 80, 110, 160, 250],   dtype=np.float32),   # Watch (~28/wk)
    4: np.array([0, 10, 25, 40, 60, 80, 110, 150, 200, 280, 400], dtype=np.float32),   # AirPods (~70/wk)
}

# Inventory buckets (same for all products)
INV_EDGES = np.array([0, 3, 6, 10, 15, 20, 28, 38, 50, 65, 80, 100, 120, 140, 170], dtype=np.float32)
N_INV = len(INV_EDGES) - 1  # 14
N_FC = 10  # forecast buckets (indices 0-9)

def _disc(val, edges):
    idx = int(np.searchsorted(edges, val, side="right")) - 1
    return max(0, min(idx, len(edges) - 2))


class QLearningAgent:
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
        if train and np.random.rand() < self.eps:
            return np.random.randint(q.shape[2])
        return int(np.argmax(q[inv_b, fc_b]))

    def act(self, state, train=True):
        """Return order qty (5,) based on inventory + forecast."""
        inv = np.clip(state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        fc = state[5:10] * 100.0  # denormalise forecast
        order = np.zeros(5)
        for p in range(5):
            ib = _disc(inv[p], INV_EDGES)
            fb = _disc(fc[p], FC_EDGES[p])
            ab = self._act_bin(self.Q[p], ib, fb, train)
            acts = ACTION_VALS[p]
            order[p] = min(acts[ab], MAX_ORDER[p]) if ab < len(acts) else MAX_ORDER[p]
        return order

    def train_step(self, state, action, reward, next_state, done):
        inv = np.clip(state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        n_inv = np.clip(next_state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        fc = state[5:10] * 100.0
        n_fc = next_state[5:10] * 100.0
        for p in range(5):
            ib = _disc(inv[p], INV_EDGES)
            fb = _disc(fc[p], FC_EDGES[p])
            # Find action bucket nearest to the taken action
            acts = np.array(ACTION_VALS[p])
            ab = np.argmin(np.abs(acts - max(0, min(action[p], MAX_ORDER[p]))))
            # Next state
            nib = _disc(n_inv[p], INV_EDGES)
            nfb = _disc(n_fc[p], FC_EDGES[p])
            best_next = np.max(self.Q[p][nib, nfb])
            td_target = reward / 5 + (0 if done else self.gamma * best_next)
            self.Q[p][ib, fb, ab] += self.lr * (td_target - self.Q[p][ib, fb, ab])

    def on_ep_end(self):
        self.eps = max(self.eps * self.eps_decay, self.eps_min)

    def train_episode(self, env, episodes=100):
        best_cost = float("inf")
        for ep in range(episodes):
            state = env.reset()
            done = False
            ep_cost = 0
            while not done:
                action = self.act(state, train=True)
                ns, r, done, info = env.step(action)
                self.train_step(state, action, r, ns, done)
                state = ns
                ep_cost += info["total_cost"]
            self.on_ep_end()
            if ep_cost < best_cost:
                best_cost = ep_cost
        self.eps = 0.01
        return best_cost
