"""Tests for configuration, logging, seeding, and path helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from utils.config_loader import load_config, save_config
from utils.logger import setup_logging
from utils.paths import repo_root, resolve_path
from utils.seed import set_global_seed


def test_load_default_config_contains_rl_keys():
    config = load_config()
    assert "rl_agent" in config
    assert config["rl_agent"]["action_dim"] == 17
    assert config["rl_agent"]["device"] in {"auto", "cpu", "cuda", "cuda:0"}
    assert Path(config["_config_path"]).name == "default_config.yaml"


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does-not-exist.yaml")


def test_load_config_rejects_non_mapping(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_empty_yaml_falls_back_to_defaults(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    config = load_config(path)
    assert config["design_goals"]["performance"] == 1.0


def test_save_and_reload_config(tmp_path):
    path = tmp_path / "out.yaml"
    save_config({"training": {"seed": 7}, "logging": {"level": "DEBUG"}}, path)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert loaded["training"]["seed"] == 7


def test_setup_logging_console_only(tmp_path):
    logger = setup_logging(
        {
            "level": "INFO",
            "log_dir": str(tmp_path / "logs"),
            "log_to_file": False,
            "log_to_console": True,
        }
    )
    assert logger.handlers
    logger.info("utils test message")


def test_set_global_seed_is_deterministic():
    set_global_seed(123)
    a = [random.random() for _ in range(5)]
    b = np.random.rand(5)
    set_global_seed(123)
    assert [random.random() for _ in range(5)] == a
    np.testing.assert_allclose(np.random.rand(5), b)


def test_resolve_path_relative_to_repo():
    resolved = resolve_path("configs/default_config.yaml")
    assert resolved == repo_root() / "configs" / "default_config.yaml"
    assert resolved.exists()
