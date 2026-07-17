"""
Q-learning agent for weekly retail inventory ordering.
Discretized state per product: inventory bucket → order action.
"""
import numpy as np
from config import MAX_ORDER, MAX_CAPACITY

N_BUCKETS = 12               # inventory: 0,5,10,20,30,40,60,80,100,150,200,250+
N_ACTIONS = 10               # order: 0,5,10,15,20,30,40,60,80,100

_BUCKET_EDGES = np.array([0, 5, 10, 20, 30, 40, 60, 80, 100, 150, 200, 250])
_ACTION_VALS  = np.array([0, 5, 10, 15, 20, 30, 40, 60, 80, 100])

def _discretize(val, edges):
    return max(0, min(int(np.searchsorted(edges, val, side="right")) - 1, len(edges) - 2))

class QLearningAgent:
    """Tabular Q-learning per product with ε-greedy exploration."""
    def __init__(self, lr=0.1, gamma=0.99, eps=0.3, eps_decay=0.995, eps_min=0.01):
        self.lr = lr
        self.gamma = gamma
        self.eps = eps
        self.eps_decay = eps_decay
        self.eps_min = eps_min
        # Q-tables: one per product, shape (N_BUCKETS, N_ACTIONS)
        self.Q = [np.zeros((N_BUCKETS, N_ACTIONS)) for _ in range(5)]

    def _act_bin(self, q, state_bin, train):
        if train and np.random.rand() < self.eps:
            return np.random.randint(N_ACTIONS)
        return int(np.argmax(q[state_bin]))

    def act(self, state, train=True):
        """Return order qty array (5,) for the whole store."""
        inv = np.clip(state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        order = np.zeros(5)
        for p in range(5):
            sb = _discretize(inv[p], _BUCKET_EDGES)
            ab = self._act_bin(self.Q[p], sb, train)
            order[p] = min(_ACTION_VALS[ab], MAX_ORDER[p])
        return order

    def train_step(self, state, action, reward, next_state, done):
        """Update Q-table after one week."""
        inv = np.clip(state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        n_inv = np.clip(next_state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        for p in range(5):
            sb = _discretize(inv[p], _BUCKET_EDGES)
            ab = _discretize(action[p], _ACTION_VALS)
            nsb = _discretize(n_inv[p], _BUCKET_EDGES)
            # Q-learning: target = max over next actions
            best_next = np.max(self.Q[p][nsb])
            td_target = reward/5 + (0 if done else self.gamma * best_next)
            self.Q[p][sb, ab] += self.lr * (td_target - self.Q[p][sb, ab])

    def on_ep_end(self):
        self.eps = max(self.eps * self.eps_decay, self.eps_min)

    def train_episode(self, env, episodes=100):
        """Train for a number of full-year episodes."""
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
        self.eps = 0.01  # near-greedy after training
        return best_cost
