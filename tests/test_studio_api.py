"""Studio API tests wrapping the real offline RL benchmark."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cda_studio.ppa import extract_ppa, pareto_front, path_delay_ns
from cda_studio.runner import DEFAULT_BENCHMARK, run_studio_optimization
from cda_studio.server import app

ROOT = Path(__file__).resolve().parent.parent


def _load_benchmark():
    path = ROOT / "scripts" / "benchmark_agent.py"
    spec = importlib.util.spec_from_file_location("cda_benchmark_agent_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["environment"] == "offline_surrogate_ppa"
    assert payload["benchmark"]["seed"] == 42


def test_default_benchmark_matches_verified_seed42(client):
    response = client.get("/api/benchmarks/default")
    assert response.status_code == 200
    payload = response.json()
    assert payload["seed"] == 42
    assert payload["episodes"] == 30
    assert payload["untrained_policy"]["mean_reward"] == pytest.approx(21.86333333333335)
    assert payload["trained_policy"]["mean_reward"] == pytest.approx(50.53)
    assert payload["reward_lift"] == pytest.approx(28.66666666666665)
    assert payload["convergence"]["episode"] == 5
    assert payload["convergence"]["converged"] is True
    assert len(payload["train_episode_rewards"]) == 30
    assert len(payload["reward_curve"]) == 30
    assert payload["ppa"]["baseline"]["area"] == pytest.approx(120000.0)
    assert payload["ppa"]["baseline"]["power"] == pytest.approx(180.0)
    assert payload["ppa"]["baseline"]["delay"] == pytest.approx(10.4)
    assert payload["pass_trace"]
    assert payload["pareto"]["front"]
    assert "mean_inference_ms" in payload["latency"]


def test_default_benchmark_matches_cli_runner():
    bench = _load_benchmark()
    official = bench.run_benchmark(seed=42, episodes=30, eval_episodes=8, max_steps=24)
    studio = run_studio_optimization(**DEFAULT_BENCHMARK)
    assert studio["untrained_policy"]["mean_reward"] == pytest.approx(official["untrained_policy"]["mean_reward"])
    assert studio["trained_policy"]["mean_reward"] == pytest.approx(official["trained_policy"]["mean_reward"])
    assert studio["train_episode_rewards"] == pytest.approx(official["train_episode_rewards"])
    assert studio["convergence"]["episode"] == official["convergence"]["episode"]


def test_run_optimization_returns_curve_pareto_and_trace(client):
    response = client.post(
        "/api/run",
        json={
            "seed": 7,
            "episodes": 4,
            "eval_episodes": 2,
            "max_steps": 8,
            "weights": {"area": 0.5, "power": 0.9, "delay": 1.0},
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["seed"] == 7
    assert payload["episodes"] == 4
    assert payload["weights"]["power"] == pytest.approx(0.9)
    assert len(payload["reward_curve"]) == 4
    assert len(payload["train_episode_rewards"]) == 4
    assert payload["pass_trace"]
    step = payload["pass_trace"][0]
    assert "action_name" in step
    assert "delta_area" in step
    assert "delta_power" in step
    assert "delta_delay" in step
    assert payload["pareto"]["points"]
    assert payload["pareto"]["front"]
    assert payload["cached"] is False


def test_run_rejects_invalid_episode_count(client):
    response = client.post("/api/run", json={"episodes": 0})
    assert response.status_code == 422


def test_path_delay_and_pareto_helpers():
    assert path_delay_ns(-0.4, 10.0) == pytest.approx(10.4)
    metrics = {
        "stage": "synthesized",
        "timing": {"wns": -0.4},
        "power": {"total": 180.0},
        "area": {"total": 120000.0, "utilization": 0.52},
    }
    ppa = extract_ppa(metrics)
    assert ppa["delay"] == pytest.approx(10.4)
    front = pareto_front(
        [
            {"id": "a", "area": 10, "power": 10, "delay": 10},
            {"id": "b", "area": 12, "power": 12, "delay": 12},
            {"id": "c", "area": 9, "power": 11, "delay": 10},
        ]
    )
    ids = {item["id"] for item in front}
    assert "b" not in ids
    assert "a" in ids
    assert "c" in ids
