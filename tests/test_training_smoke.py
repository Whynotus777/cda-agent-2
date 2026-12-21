"""Training smoke tests for the DQN loop and CLI entrypoints."""

from __future__ import annotations

from pathlib import Path

from agent import CDAAgent, main as agent_main
from core.rl_optimizer.rl_agent import RLAgent
from train_rl_agent import train
from core.world_model.design_state import DesignState


def test_dqn_training_smoke_improves_or_runs(offline_env, tmp_path, seed):
    agent = RLAgent(
        state_dim=offline_env.get_state_dim(),
        action_dim=offline_env.get_action_dim(),
        learning_rate=1e-3,
        device="cpu",
        seed=seed,
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay=40,
    )
    rewards = []
    for episode in range(6):
        state, _ = offline_env.reset(seed=seed + episode)
        total = 0.0
        done = False
        while not done:
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, _ = offline_env.step(action)
            done = terminated or truncated
            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train_step(batch_size=8)
            if len(agent.replay_buffer) >= 8:
                assert loss is None or isinstance(loss, float)
            total += reward
            state = next_state
        rewards.append(total)
        agent.update_target_network()

    ckpt = tmp_path / "smoke.pt"
    agent.save_checkpoint(str(ckpt))
    assert ckpt.exists()
    assert len(rewards) == 6
    assert all(isinstance(r, float) for r in rewards)


def test_train_rl_agent_offline_entrypoint(tmp_path):
    stats = train(
        design_name="simple_counter",
        episodes=3,
        seed=42,
        offline=True,
        algorithm="dqn",
        max_steps=6,
        checkpoint_dir=str(tmp_path / "ckpts"),
        tensorboard_log=str(tmp_path / "tb"),
        save_path=str(tmp_path / "model.pt"),
        work_dir=str(tmp_path / "work"),
    )
    assert stats["algorithm"] == "dqn"
    assert stats["episodes"] == 3
    assert Path(stats["checkpoint"]).exists()
    assert len(stats["episode_rewards"]) == 3


def test_agent_rl_optimization_offline(tmp_config):
    agent = CDAAgent(config_path=str(tmp_config), offline=True, seed=42)
    agent.current_design = DesignState("smoke")
    summary = agent.run_rl_optimization({"episodes": 2, "goals": {"performance": 1.0, "power": 0.5, "area": 0.5}})
    assert summary["status"] == "ok"
    assert summary["episodes"] == 2
    assert len(summary["episode_rewards"]) == 2


def test_agent_cli_rl_optimize(tmp_config, capsys):
    summary = agent_main(
        ["--config", str(tmp_config), "--offline", "--seed", "42", "--rl-optimize", "--episodes", "1"]
    )
    captured = capsys.readouterr()
    assert summary["status"] == "ok"
    assert "mean_reward" in captured.out
