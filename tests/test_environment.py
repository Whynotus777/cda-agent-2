"""Environment reset/step invariants."""

from __future__ import annotations

import numpy as np
import pytest

from core.rl_optimizer.actions import ActionSpace
from core.rl_optimizer.factory import make_offline_env
from core.rl_optimizer.reward import RewardCalculator


def test_action_space_has_seventeen_actions():
    assert ActionSpace.get_action_count() == 17


def test_reset_returns_state_and_info(offline_env, seed):
    state, info = offline_env.reset(seed=seed)
    assert isinstance(state, np.ndarray)
    assert state.shape == (offline_env.get_state_dim(),)
    assert state.dtype == np.float32
    assert "initial_metrics" in info
    assert offline_env.observation_space.contains(state)


def test_step_returns_gymnasium_five_tuple(offline_env):
    offline_env.reset(seed=0)
    next_state, reward, terminated, truncated, info = offline_env.step(16)
    assert next_state.shape == (offline_env.get_state_dim(),)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["action"] == 16
    assert "metrics" in info


def test_invalid_action_raises(offline_env):
    offline_env.reset(seed=0)
    with pytest.raises(ValueError):
        offline_env.step(99)


def test_reset_restores_initial_metrics(offline_env, seed):
    state0, info0 = offline_env.reset(seed=seed)
    offline_env.step(5)  # upsize critical cells changes timing/power
    state1, _ = offline_env.reset(seed=seed)
    np.testing.assert_allclose(state0, state1)
    assert info0["initial_metrics"]["timing"]["wns"] == offline_env.design_state.metrics.timing.worst_negative_slack


def test_same_seed_replays_identical_trajectory():
    env_a = make_offline_env(seed=123, max_steps=8)
    env_b = make_offline_env(seed=123, max_steps=8)
    rewards_a = []
    rewards_b = []
    env_a.reset(seed=123)
    env_b.reset(seed=123)
    for action in [5, 7, 2, 16, 10]:
        _, ra, term_a, trunc_a, _ = env_a.step(action)
        _, rb, term_b, trunc_b, _ = env_b.step(action)
        rewards_a.append(ra)
        rewards_b.append(rb)
        if term_a or trunc_a or term_b or trunc_b:
            break
    np.testing.assert_allclose(rewards_a, rewards_b)


def test_episode_truncates_at_max_steps():
    env = make_offline_env(seed=1, max_steps=3)
    env.reset(seed=1)
    truncated = False
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(16)
        if terminated:
            break
    assert truncated or terminated
    assert env.current_step == 3 or terminated


def test_noop_does_not_change_wns_without_noise(offline_env):
    offline_env.reset(seed=0)
    # Surrogate adds tiny RNG noise; WNS should stay close after NO_OP.
    wns_before = offline_env.design_state.metrics.timing.worst_negative_slack
    offline_env.step(16)
    wns_after = offline_env.design_state.metrics.timing.worst_negative_slack
    assert abs(wns_after - wns_before) < 0.05


def test_upsize_improves_wns_relative_to_noop():
    env_up = make_offline_env(seed=5, max_steps=4)
    env_noop = make_offline_env(seed=5, max_steps=4)
    env_up.reset(seed=5)
    env_noop.reset(seed=5)
    env_up.step(5)
    env_noop.step(16)
    assert (
        env_up.design_state.metrics.timing.worst_negative_slack
        > env_noop.design_state.metrics.timing.worst_negative_slack
    )


def test_reward_calculator_handles_empty_goals():
    calc = RewardCalculator({})
    reward = calc.calculate_reward(
        current_metrics={
            "timing": {"wns": -0.2, "violations": 1},
            "power": {"total": 100.0},
            "area": {"utilization": 0.7},
            "routing": {"drc_violations": 0},
        },
        action_result={"success": True, "metrics_delta": {"wns_delta": 0.1}},
    )
    assert isinstance(reward, float)


def test_failed_action_is_penalized():
    calc = RewardCalculator({"performance": 1.0, "power": 0.5, "area": 0.5})
    assert calc.calculate_reward({}, {"success": False}) == -1.0
