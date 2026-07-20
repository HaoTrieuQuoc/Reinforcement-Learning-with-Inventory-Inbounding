"""Kiểm tra Q-learning/SARSA học đúng theo per-product reward, không chia đều."""

import numpy as np
import pytest

from agent.q_learning import QLearningAgent
from agent.sarsa import SARSAAgent


def _fake_state():
    return np.zeros(26, dtype=np.float32)


def test_q_learning_uses_per_product_reward_not_even_split():
    """Sản phẩm 0 có reward dương lớn, các sản phẩm khác reward âm — nếu vẫn
    chia đều reward/5, Q-table của sản phẩm 0 sẽ không tách biệt được khỏi
    các sản phẩm còn lại."""
    agent = QLearningAgent(lr=1.0, gamma=0.0)
    state = _fake_state()
    action = np.zeros(5)
    per_product_reward = np.array([100.0, -50.0, -50.0, -50.0, -50.0], dtype=np.float32)
    scalar_reward = float(np.sum(per_product_reward))  # = -100, chia đều sẽ ra -20 cho mọi sp

    agent.train_step(state, action, scalar_reward, state, done=True, per_product_reward=per_product_reward)

    ib, fb, ab = 0, 0, 0
    assert agent.Q[0][ib, fb, ab] == pytest.approx(100.0)
    assert agent.Q[1][ib, fb, ab] == pytest.approx(-50.0)
    # If it had used the even split, Q[0] would be -20.0 instead of 100.0.
    assert agent.Q[0][ib, fb, ab] != pytest.approx(scalar_reward / 5)


def test_q_learning_falls_back_to_even_split_without_per_product_reward():
    """Không truyền per_product_reward vẫn hoạt động như trước (backward-compatible)."""
    agent = QLearningAgent(lr=1.0, gamma=0.0)
    state = _fake_state()
    action = np.zeros(5)

    agent.train_step(state, action, reward=100.0, next_state=state, done=True)

    ib, fb, ab = 0, 0, 0
    assert agent.Q[0][ib, fb, ab] == pytest.approx(20.0)


def test_sarsa_uses_per_product_reward_not_even_split():
    agent = SARSAAgent(lr=1.0, gamma=0.0)
    state = _fake_state()
    action = np.zeros(5)
    next_action = np.zeros(5)
    per_product_reward = np.array([100.0, -50.0, -50.0, -50.0, -50.0], dtype=np.float32)
    scalar_reward = float(np.sum(per_product_reward))

    agent.train_step(
        state, action, scalar_reward, state, done=True,
        next_action=next_action, per_product_reward=per_product_reward,
    )

    ib, fb, ab = 0, 0, 0
    assert agent.Q[0][ib, fb, ab] == pytest.approx(100.0)
    assert agent.Q[1][ib, fb, ab] == pytest.approx(-50.0)
    assert agent.Q[0][ib, fb, ab] != pytest.approx(scalar_reward / 5)


def test_sarsa_falls_back_to_even_split_without_per_product_reward():
    agent = SARSAAgent(lr=1.0, gamma=0.0)
    state = _fake_state()
    action = np.zeros(5)
    next_action = np.zeros(5)

    agent.train_step(state, action, reward=100.0, next_state=state, done=True, next_action=next_action)

    ib, fb, ab = 0, 0, 0
    assert agent.Q[0][ib, fb, ab] == pytest.approx(20.0)


def test_q_learning_train_episode_passes_per_product_reward_from_env(monkeypatch):
    """Đảm bảo train_episode thực sự lấy info['per_product_reward'] từ env,
    không chỉ hoạt động đúng khi gọi train_step thủ công."""
    import env.weekly_retail_env as wre
    from env.advanced_demand_generator import HolidayDemandGenerator

    captured = {}
    original_train_step = QLearningAgent.train_step

    def spy_train_step(self, state, action, reward, next_state, done, per_product_reward=None):
        captured["called_with_per_product_reward"] = per_product_reward is not None
        return original_train_step(self, state, action, reward, next_state, done, per_product_reward)

    monkeypatch.setattr(QLearningAgent, "train_step", spy_train_step)

    env = wre.WeeklyRetailEnv(HolidayDemandGenerator(seed=0))
    agent = QLearningAgent()
    agent.train_episode(env, episodes=1)

    assert captured["called_with_per_product_reward"] is True


def test_sarsa_train_episode_passes_per_product_reward_from_env(monkeypatch):
    """Same guarantee as the Q-learning test above, but for SARSA's
    train_episode — it inherits/overrides train_step independently, so a
    regression here would not be caught by the Q-learning test alone."""
    import env.weekly_retail_env as wre
    from env.advanced_demand_generator import HolidayDemandGenerator

    captured = {}
    original_train_step = SARSAAgent.train_step

    def spy_train_step(self, state, action, reward, next_state, done, next_action, per_product_reward=None):
        captured["called_with_per_product_reward"] = per_product_reward is not None
        return original_train_step(self, state, action, reward, next_state, done, next_action, per_product_reward)

    monkeypatch.setattr(SARSAAgent, "train_step", spy_train_step)

    env = wre.WeeklyRetailEnv(HolidayDemandGenerator(seed=0))
    agent = SARSAAgent()
    agent.train_episode(env, episodes=1)

    assert captured["called_with_per_product_reward"] is True
