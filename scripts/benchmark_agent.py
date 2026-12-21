#!/usr/bin/env python3
"""
Fast, reproducible RL benchmark for the CDA agent.

Runs on the offline surrogate environment so results do not depend on Yosys,
DREAMPlace, CUDA, or Ollama. Reports episode reward, convergence, and latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.rl_optimizer.factory import make_offline_env
from core.rl_optimizer.rl_agent import RLAgent
from utils.seed import set_global_seed


def _run_episode(env, policy, explore: bool, seed: int) -> Dict:
    state, _ = env.reset(seed=seed)
    total = 0.0
    steps = 0
    done = False
    latencies = []
    while not done:
        t0 = time.perf_counter()
        action = policy(state, explore)
        latencies.append(time.perf_counter() - t0)
        state, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        total += float(reward)
        steps += 1
    return {
        "reward": total,
        "steps": steps,
        "inference_latency_s": statistics.mean(latencies) if latencies else 0.0,
    }


def evaluate_policy(env, agent: RLAgent, episodes: int, seed: int) -> Dict:
    rewards = []
    latencies = []
    for i in range(episodes):
        result = _run_episode(
            env,
            lambda state, explore: agent.select_action(state, explore=False),
            explore=False,
            seed=seed + 1000 + i,
        )
        rewards.append(result["reward"])
        latencies.append(result["inference_latency_s"])
    return {
        "mean_reward": float(statistics.mean(rewards)),
        "std_reward": float(statistics.pstdev(rewards) if len(rewards) > 1 else 0.0),
        "min_reward": float(min(rewards)),
        "max_reward": float(max(rewards)),
        "mean_inference_latency_ms": float(statistics.mean(latencies) * 1000.0),
        "episode_rewards": rewards,
    }


def train_agent(env, agent: RLAgent, episodes: int, seed: int) -> Dict:
    episode_rewards: List[float] = []
    train_step_times: List[float] = []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total = 0.0
        done = False
        while not done:
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            agent.store_transition(state, action, reward, next_state, done)
            t0 = time.perf_counter()
            agent.train_step(batch_size=32)
            train_step_times.append(time.perf_counter() - t0)
            total += float(reward)
            state = next_state
        if episode % 5 == 0:
            agent.update_target_network()
        episode_rewards.append(total)
    return {
        "episode_rewards": episode_rewards,
        "mean_train_step_latency_ms": float(statistics.mean(train_step_times) * 1000.0) if train_step_times else 0.0,
    }


def convergence_episode(rewards: List[float], window: int = 5) -> Dict:
    if not rewards:
        return {"converged": False, "episode": None, "moving_average": []}
    moving = []
    for i in range(len(rewards)):
        start = max(0, i - window + 1)
        moving.append(sum(rewards[start : i + 1]) / (i - start + 1))
    baseline = moving[0]
    target = baseline + 0.15 * abs(baseline) if baseline != 0 else 1.0
    episode = None
    for i, value in enumerate(moving):
        if i + 1 >= window and value >= target:
            episode = i + 1
            break
    return {
        "converged": episode is not None,
        "episode": episode,
        "window": window,
        "baseline_moving_average": moving[0],
        "final_moving_average": moving[-1],
        "improvement": moving[-1] - moving[0],
        "moving_average": moving,
    }


def run_benchmark(
    seed: int = 42,
    episodes: int = 30,
    eval_episodes: int = 8,
    max_steps: int = 24,
) -> Dict:
    set_global_seed(seed)
    env = make_offline_env(seed=seed, max_steps=max_steps)
    agent = RLAgent(
        state_dim=env.get_state_dim(),
        action_dim=env.get_action_dim(),
        learning_rate=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=max(40, episodes * 3),
        device="cpu",
        seed=seed,
    )

    random_eval = evaluate_policy(env, agent, eval_episodes, seed)
    train_stats = train_agent(env, agent, episodes, seed)
    trained_eval = evaluate_policy(env, agent, eval_episodes, seed)
    convergence = convergence_episode(train_stats["episode_rewards"])

    results = {
        "seed": seed,
        "episodes": episodes,
        "eval_episodes": eval_episodes,
        "max_steps": max_steps,
        "device": str(agent.device),
        "untrained_policy": {
            "mean_reward": random_eval["mean_reward"],
            "std_reward": random_eval["std_reward"],
        },
        "random_policy": {
            "mean_reward": random_eval["mean_reward"],
            "std_reward": random_eval["std_reward"],
        },
        "trained_policy": {
            "mean_reward": trained_eval["mean_reward"],
            "std_reward": trained_eval["std_reward"],
            "min_reward": trained_eval["min_reward"],
            "max_reward": trained_eval["max_reward"],
        },
        "reward_lift": trained_eval["mean_reward"] - random_eval["mean_reward"],
        "convergence": {
            "converged": convergence["converged"],
            "episode": convergence["episode"],
            "baseline_moving_average": convergence["baseline_moving_average"],
            "final_moving_average": convergence["final_moving_average"],
            "improvement": convergence["improvement"],
        },
        "latency": {
            "mean_inference_ms": trained_eval["mean_inference_latency_ms"],
            "mean_train_step_ms": train_stats["mean_train_step_latency_ms"],
        },
        "train_episode_rewards": train_stats["episode_rewards"],
    }
    return results


def format_report(results: Dict) -> str:
    conv = results["convergence"]
    lines = [
        "CDA RL Agent Benchmark",
        "=======================",
        f"seed:                 {results['seed']}",
        f"train episodes:       {results['episodes']}",
        f"eval episodes:        {results['eval_episodes']}",
        f"device:               {results['device']}",
        "",
        "Episode reward",
        f"  untrained mean:     {results['untrained_policy']['mean_reward']:.3f} ± {results['untrained_policy']['std_reward']:.3f}",
        f"  trained mean:       {results['trained_policy']['mean_reward']:.3f} ± {results['trained_policy']['std_reward']:.3f}",
        f"  reward lift:        {results['reward_lift']:.3f}",
        "",
        "Convergence",
        f"  converged:          {conv['converged']}",
        f"  episode:            {conv['episode']}",
        f"  baseline MA:        {conv['baseline_moving_average']:.3f}",
        f"  final MA:           {conv['final_moving_average']:.3f}",
        f"  improvement:        {conv['improvement']:.3f}",
        "",
        "Latency",
        f"  inference:          {results['latency']['mean_inference_ms']:.3f} ms",
        f"  train step:         {results['latency']['mean_train_step_ms']:.3f} ms",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproducible CDA RL agent benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=24)
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    return parser


def main(argv=None) -> Dict:
    args = build_arg_parser().parse_args(argv)
    results = run_benchmark(
        seed=args.seed,
        episodes=args.episodes,
        eval_episodes=args.eval_episodes,
        max_steps=args.max_steps,
    )
    print(format_report(results))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        serializable = dict(results)
        output.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        print(f"\nWrote {output}")
    return results


if __name__ == "__main__":
    main()
