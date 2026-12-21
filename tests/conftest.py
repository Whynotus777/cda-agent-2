"""Shared pytest fixtures for the CDA RL agent."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from core.rl_optimizer.factory import make_offline_env
from utils.seed import set_global_seed


def pytest_configure(config):
    config.addinivalue_line("markers", "eda: tests that require Yosys or other EDA tools")


def pytest_collection_modifyitems(config, items):
    yosys_missing = shutil.which("yosys") is None
    skip_eda = pytest.mark.skip(reason="Yosys is not installed")
    for item in items:
        if yosys_missing and (
            "eda" in item.keywords
            or item.path.name in {"test_eda_flow_simple.py", "test_end_to_end_flow.py"}
            or "integration" in str(item.path)
        ):
            item.add_marker(skip_eda)


@pytest.fixture
def seed():
    set_global_seed(42)
    return 42


@pytest.fixture
def offline_env(seed):
    return make_offline_env(seed=seed, max_steps=16)


@pytest.fixture
def tmp_config(tmp_path: Path) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text(
        """
logging:
  level: WARNING
  log_dir: {log_dir}
  log_to_file: false
  log_to_console: false
training:
  max_episodes: 2
  max_steps_per_episode: 4
  checkpoint_dir: {ckpt}
  seed: 42
  offline: true
rl_agent:
  device: cpu
  seed: 42
  batch_size: 8
""".format(
            log_dir=tmp_path / "logs",
            ckpt=tmp_path / "checkpoints",
        ),
        encoding="utf-8",
    )
    return config
