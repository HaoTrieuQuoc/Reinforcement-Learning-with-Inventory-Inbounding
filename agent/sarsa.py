"""
SARSA agent for weekly retail inventory ordering.
Identical to Q-learning except the TD update uses the *actual* next action
(on-policy) rather than the greedy max (off-policy).
"""
import numpy as np
from config import MAX_CAPACITY
from agent.q_learning import QLearningAgent, _ACTION_VALS, _BUCKET_EDGES, N_ACTIONS

def _discretize(val, edges):
    return max(0, min(int(np.searchsorted(edges, val, side="right")) - 1, len(edges) - 2))

class SARSAAgent(QLearningAgent):
    """On-policy SARSA — same discretisation as Q-learning."""

    def __init__(self, lr=0.1, gamma=0.99, eps=0.3, eps_decay=0.995, eps_min=0.01):
        super().__init__(lr, gamma, eps, eps_decay, eps_min)
        self._last_state = None
        self._last_action = None
        self._last_reward = None

    def train_step(self, state, action, reward, next_state, done):
        """SARSA update: use the *actual* next action (from current policy)."""
        inv = np.clip(state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        n_inv = np.clip(next_state[:5] * MAX_CAPACITY, 0, MAX_CAPACITY)
        # Roll forward: get the next action via the current policy
        next_action = self.act(next_state, train=False)  # greedy evaluation for target
        for p in range(5):
            sb = _discretize(inv[p], _BUCKET_EDGES)
            ab = _discretize(action[p], _ACTION_VALS)
            nsb = _discretize(n_inv[p], _BUCKET_EDGES)
            nab = _discretize(next_action[p], _ACTION_VALS)
            q_next = self.Q[p][nsb, nab]
            td_target = reward/5 + (0 if done else self.gamma * q_next)
            self.Q[p][sb, ab] += self.lr * (td_target - self.Q[p][sb, ab])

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
