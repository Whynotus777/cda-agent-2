"""Studio runner wrapping the real offline surrogate RL benchmark."""

from __future__ import annotations

import importlib.util
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from core.rl_optimizer.actions import ActionSpace
from core.rl_optimizer.factory import DEFAULT_GOALS, make_offline_env
from core.rl_optimizer.rl_agent import RLAgent
from utils.seed import set_global_seed

from cda_studio.ppa import DEFAULT_CLOCK_PERIOD_NS, extract_ppa, pareto_front

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_BENCHMARK = {
    "seed": 42,
    "episodes": 30,
    "eval_episodes": 8,
    "max_steps": 24,
    "weights": {
        "area": float(DEFAULT_GOALS["area"]),
        "power": float(DEFAULT_GOALS["power"]),
        "delay": float(DEFAULT_GOALS["performance"]),
    },
}

_RUN_LOCK = threading.Lock()
_BENCHMARK_MODULE = None


def _benchmark_module():
    global _BENCHMARK_MODULE
    if _BENCHMARK_MODULE is None:
        path = ROOT / "scripts" / "benchmark_agent.py"
        spec = importlib.util.spec_from_file_location("cda_benchmark_agent", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load benchmark runner from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BENCHMARK_MODULE = module
    return _BENCHMARK_MODULE


def normalize_weights(weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    raw = dict(DEFAULT_BENCHMARK["weights"])
    if weights:
        for key in ("area", "power", "delay"):
            if key in weights and weights[key] is not None:
                raw[key] = float(weights[key])
    if sum(raw.values()) <= 0:
        raw = dict(DEFAULT_BENCHMARK["weights"])
    return raw


def design_goals_from_weights(weights: Dict[str, float]) -> Dict[str, float]:
    return {
        "performance": float(weights["delay"]),
        "power": float(weights["power"]),
        "area": float(weights["area"]),
    }


def _make_agent(env, seed: int, episodes: int) -> RLAgent:
    return RLAgent(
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


def _clock_period(env) -> float:
    period = getattr(env.design_state, "clock_period", None)
    return float(period) if period else DEFAULT_CLOCK_PERIOD_NS


def _ppa_from_env(env) -> Dict:
    return extract_ppa(env.design_state.get_metrics_summary(), _clock_period(env))


def _delta(after: Optional[float], before: Optional[float]) -> Optional[float]:
    if after is None or before is None:
        return None
    return float(after) - float(before)


def run_traced_episode(env, agent: RLAgent, seed: int, explore: bool = False) -> Dict:
    """Run one greedy or exploratory episode and record the synthesis pass trace."""
    state, info = env.reset(seed=seed)
    clock = _clock_period(env)
    initial_metrics = info.get("initial_metrics") or env.design_state.get_metrics_summary()
    initial_ppa = extract_ppa(initial_metrics, clock)
    prev = initial_ppa
    steps: List[Dict] = []
    total = 0.0
    latencies: List[float] = []
    done = False
    while not done:
        t0 = time.perf_counter()
        action = int(agent.select_action(state, explore=explore))
        latencies.append(time.perf_counter() - t0)
        next_state, reward, terminated, truncated, step_info = env.step(action)
        metrics = step_info.get("metrics") or env.design_state.get_metrics_summary()
        ppa = extract_ppa(metrics, clock)
        action_name = ActionSpace.get_action_name(action)
        steps.append(
            {
                "step": int(step_info.get("step") or len(steps) + 1),
                "action": action,
                "action_name": action_name,
                "description": ActionSpace(env.simulation_engine, env.design_state, env.world_model).get_action_description(action),
                "reward": float(reward),
                "area": ppa["area"],
                "power": ppa["power"],
                "delay": ppa["delay"],
                "wns": ppa["wns"],
                "utilization": ppa["utilization"],
                "stage": ppa["stage"],
                "delta_area": _delta(ppa["area"], prev["area"]),
                "delta_power": _delta(ppa["power"], prev["power"]),
                "delta_delay": _delta(ppa["delay"], prev["delay"]),
            }
        )
        prev = ppa
        total += float(reward)
        state = next_state
        done = bool(terminated or truncated)
    return {
        "seed": seed,
        "reward": total,
        "steps": steps,
        "initial": initial_ppa,
        "final": prev,
        "mean_inference_latency_ms": float(statistics.mean(latencies) * 1000.0) if latencies else 0.0,
    }


def _point(label: str, source: str, ppa: Dict, extra: Optional[Dict] = None) -> Dict:
    point = {
        "id": label,
        "source": source,
        "area": ppa.get("area"),
        "power": ppa.get("power"),
        "delay": ppa.get("delay"),
        "wns": ppa.get("wns"),
    }
    if extra:
        point.update(extra)
    return point


def _collect_pareto(baseline: Dict, untrained_trace: Dict, trained_trace: Dict, train_finals: List[Dict]) -> Dict:
    points = [_point("baseline-synthesis", "baseline", baseline, {"step": 0})]
    for step in untrained_trace.get("steps") or []:
        points.append(
            _point(
                f"untrained-{step['step']}",
                "untrained",
                step,
                {"step": step["step"], "action_name": step["action_name"]},
            )
        )
    for step in trained_trace.get("steps") or []:
        points.append(
            _point(
                f"trained-{step['step']}",
                "trained",
                step,
                {"step": step["step"], "action_name": step["action_name"]},
            )
        )
    for item in train_finals:
        points.append(
            _point(
                f"train-ep-{item['episode']}",
                "training",
                item,
                {"episode": item["episode"]},
            )
        )
    front = pareto_front(points)
    front_ids = {item["id"] for item in front}
    for point in points:
        point["pareto"] = point["id"] in front_ids
    return {"points": points, "front": front}


def _reward_curve(train_rewards: List[float], untrained_mean: float, trained_mean: float) -> List[Dict]:
    curve = []
    for index, reward in enumerate(train_rewards, start=1):
        curve.append(
            {
                "episode": index,
                "train": float(reward),
                "untrained_baseline": float(untrained_mean),
                "trained_eval": float(trained_mean),
            }
        )
    return curve


def run_studio_optimization(
    seed: int = 42,
    episodes: int = 30,
    eval_episodes: int = 8,
    max_steps: int = 24,
    weights: Optional[Dict[str, float]] = None,
) -> Dict:
    """Run a real deterministic RL sweep on the offline surrogate PPA environment."""
    seed = int(seed)
    episodes = int(episodes)
    eval_episodes = int(eval_episodes)
    max_steps = int(max_steps)
    resolved_weights = normalize_weights(weights)
    goals = design_goals_from_weights(resolved_weights)
    bench = _benchmark_module()

    with _RUN_LOCK:
        set_global_seed(seed)
        env = make_offline_env(seed=seed, max_steps=max_steps, design_goals=goals)
        agent = _make_agent(env, seed=seed, episodes=episodes)

        untrained_eval = bench.evaluate_policy(env, agent, eval_episodes, seed)
        # Capture the untrained greedy trace before any weight updates.
        untrained_trace = run_traced_episode(env, agent, seed=seed + 1000, explore=False)

        train_rewards: List[float] = []
        train_finals: List[Dict] = []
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
            train_rewards.append(total)
            final_ppa = _ppa_from_env(env)
            final_ppa["episode"] = episode + 1
            train_finals.append(final_ppa)

        trained_eval = bench.evaluate_policy(env, agent, eval_episodes, seed)
        trained_trace = run_traced_episode(env, agent, seed=seed + 1000, explore=False)
        _, reset_info = env.reset(seed=seed)
        baseline = extract_ppa(reset_info["initial_metrics"], _clock_period(env))
        convergence = bench.convergence_episode(train_rewards)

    untrained_mean = float(untrained_eval["mean_reward"])
    trained_mean = float(trained_eval["mean_reward"])
    pareto = _collect_pareto(baseline, untrained_trace, trained_trace, train_finals)

    return {
        "seed": seed,
        "episodes": episodes,
        "eval_episodes": eval_episodes,
        "max_steps": max_steps,
        "device": str(agent.device),
        "weights": resolved_weights,
        "design_goals": goals,
        "environment": "offline_surrogate_ppa",
        "untrained_policy": {
            "mean_reward": untrained_mean,
            "std_reward": float(untrained_eval["std_reward"]),
            "episode_rewards": [float(v) for v in untrained_eval["episode_rewards"]],
        },
        "trained_policy": {
            "mean_reward": trained_mean,
            "std_reward": float(trained_eval["std_reward"]),
            "min_reward": float(trained_eval["min_reward"]),
            "max_reward": float(trained_eval["max_reward"]),
            "episode_rewards": [float(v) for v in trained_eval["episode_rewards"]],
        },
        "reward_lift": trained_mean - untrained_mean,
        "convergence": {
            "converged": bool(convergence["converged"]),
            "episode": convergence["episode"],
            "window": convergence.get("window", 5),
            "baseline_moving_average": float(convergence["baseline_moving_average"]),
            "final_moving_average": float(convergence["final_moving_average"]),
            "improvement": float(convergence["improvement"]),
            "moving_average": [float(v) for v in convergence.get("moving_average") or []],
        },
        "latency": {
            "mean_inference_ms": float(trained_eval["mean_inference_latency_ms"]),
            "mean_train_step_ms": float(statistics.mean(train_step_times) * 1000.0) if train_step_times else 0.0,
            "traced_inference_ms": float(trained_trace["mean_inference_latency_ms"]),
        },
        "train_episode_rewards": [float(v) for v in train_rewards],
        "reward_curve": _reward_curve(train_rewards, untrained_mean, trained_mean),
        "ppa": {
            "baseline": baseline,
            "untrained": untrained_trace["final"],
            "trained": trained_trace["final"],
            "clock_period_ns": _clock_period(env),
        },
        "pareto": pareto,
        "pass_trace": trained_trace["steps"],
        "untrained_pass_trace": untrained_trace["steps"],
        "trained_trace_reward": float(trained_trace["reward"]),
        "untrained_trace_reward": float(untrained_trace["reward"]),
        "notes": (
            "Metrics come from the deterministic offline surrogate PPA environment. "
            "They are not silicon power, performance, or area results."
        ),
    }


def run_default_benchmark() -> Dict:
    payload = run_studio_optimization(**DEFAULT_BENCHMARK)
    payload["verified_seed42"] = True
    payload["benchmark"] = "scripts/benchmark_agent.py"
    return payload
