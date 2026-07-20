import math

import numpy as np
import pytest
import torch

import config
from agent.sac_alphalr import SACAlphaLR


def make_state(inventory, forecast):
    state = np.zeros(26, dtype=np.float32)
    state[:5] = np.asarray(inventory) / config.MAX_CAPACITY
    state[5:10] = np.asarray(forecast) / 100.0
    return torch.as_tensor(state).unsqueeze(0)


def test_service_baseline_splits_coverage_gap_across_two_deliveries():
    agent = SACAlphaLR(26, 5, config.MAX_ORDER, "cpu", service_projection=True)
    state = make_state(
        inventory=[10, 10, 10, 10, 10],
        forecast=[40, 30, 20, 30, 90],
    )
    expected = np.clip(
        (
            np.array([40, 30, 20, 30, 90]) * config.SERVICE_COVERAGE_FACTOR
            - 10
        ) / len(config.RETAIL_REPLENISHMENT_DAYS),
        0,
        config.MAX_ORDER,
    )
    np.testing.assert_allclose(
        agent._service_baseline(state).numpy()[0], expected, rtol=1e-6
    )


def test_residual_policy_keeps_20_percent_actor_control():
    agent = SACAlphaLR(26, 5, config.MAX_ORDER, "cpu", service_projection=True)
    state = make_state(inventory=[0] * 5, forecast=[20, 20, 20, 20, 20])
    raw = torch.as_tensor(config.MAX_ORDER).unsqueeze(0)
    baseline = agent._service_baseline(state)
    projected = agent._project_service_action(state, raw)
    expected = (
        baseline * (1.0 - config.SAC_RESIDUAL_POLICY_WEIGHT)
        + raw * config.SAC_RESIDUAL_POLICY_WEIGHT
    )
    torch.testing.assert_close(projected, expected)


def test_residual_affine_transform_has_constant_log_probability_correction(monkeypatch):
    agent = SACAlphaLR(26, 5, config.MAX_ORDER, "cpu", service_projection=True)
    state = make_state(inventory=[0] * 5, forecast=[20] * 5)
    raw = torch.ones((1, 5), dtype=torch.float32)
    raw_log_prob = torch.tensor([[-2.0]])
    monkeypatch.setattr(agent.actor, "sample", lambda _state: (raw, raw_log_prob))

    _, projected_log_prob = agent._sample_policy(state)

    expected = raw_log_prob - 5 * math.log(config.SAC_RESIDUAL_POLICY_WEIGHT)
    assert projected_log_prob.item() == pytest.approx(expected.item())


def test_projection_can_be_disabled_for_historical_experiments():
    agent = SACAlphaLR(26, 5, config.MAX_ORDER, "cpu", service_projection=False)
    state = make_state(inventory=[0] * 5, forecast=[20] * 5)
    raw = torch.full((1, 5), 3.0)
    torch.testing.assert_close(agent._project_service_action(state, raw), raw)
