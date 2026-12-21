"""Policy inference tests for the DQN agent."""

from __future__ import annotations

import numpy as np
import torch

from core.rl_optimizer.rl_agent import RLAgent, TORCH_AVAILABLE


def test_torch_is_available():
    assert TORCH_AVAILABLE is True


def test_select_action_returns_valid_index(offline_env, seed):
    agent = RLAgent(
        state_dim=offline_env.get_state_dim(),
        action_dim=offline_env.get_action_dim(),
        device="cpu",
        seed=seed,
        epsilon_start=0.0,
        epsilon_end=0.0,
    )
    state, _ = offline_env.reset(seed=seed)
    action = agent.select_action(state, explore=False)
    assert isinstance(action, int)
    assert 0 <= action < offline_env.get_action_dim()


def test_greedy_policy_is_deterministic_for_fixed_weights(offline_env, seed):
    agent = RLAgent(
        state_dim=offline_env.get_state_dim(),
        action_dim=offline_env.get_action_dim(),
        device="cpu",
        seed=seed,
    )
    state, _ = offline_env.reset(seed=seed)
    first = agent.select_action(state, explore=False)
    second = agent.select_action(state, explore=False)
    assert first == second


def test_same_seed_produces_same_greedy_actions(offline_env):
    state, _ = offline_env.reset(seed=7)

    def greedy(seed: int) -> int:
        agent = RLAgent(
            state_dim=offline_env.get_state_dim(),
            action_dim=offline_env.get_action_dim(),
            device="cpu",
            seed=seed,
        )
        return agent.select_action(state, explore=False)

    assert greedy(99) == greedy(99)


def test_checkpoint_round_trip(offline_env, tmp_path, seed):
    agent = RLAgent(
        state_dim=offline_env.get_state_dim(),
        action_dim=offline_env.get_action_dim(),
        device="cpu",
        seed=seed,
    )
    state, _ = offline_env.reset(seed=seed)
    before = agent.select_action(state, explore=False)
    path = tmp_path / "ckpt" / "agent.pt"
    agent.save_checkpoint(str(path))
    assert path.exists()

    restored = RLAgent(
        state_dim=offline_env.get_state_dim(),
        action_dim=offline_env.get_action_dim(),
        device="cpu",
        seed=seed + 1,
    )
    restored.load_checkpoint(str(path))
    after = restored.select_action(state, explore=False)
    assert before == after
    # Weights should match exactly after load.
    for p, q in zip(agent.q_network.parameters(), restored.q_network.parameters()):
        assert torch.equal(p.cpu(), q.cpu())


def test_q_network_output_shape(offline_env, seed):
    agent = RLAgent(
        state_dim=offline_env.get_state_dim(),
        action_dim=offline_env.get_action_dim(),
        device="cpu",
        seed=seed,
    )
    state, _ = offline_env.reset(seed=seed)
    tensor = torch.as_tensor(np.asarray(state), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        q_values = agent.q_network(tensor)
    assert q_values.shape == (1, offline_env.get_action_dim())
