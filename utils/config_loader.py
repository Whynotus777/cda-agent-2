"""Configuration loader."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from .paths import repo_root, resolve_path

PathLike = Union[str, os.PathLike]

_DEFAULT_CONFIG: Dict[str, Any] = {
    "llm": {
        "model_name": "llama3:8b",
        "ollama_host": "http://localhost:11434",
        "temperature": 0.7,
        "max_tokens": 2048,
    },
    "technology": {
        "default_process_node": "7nm",
        "tech_library_path": "data/tech_libs/",
    },
    "tools": {
        "yosys_binary": "yosys",
        "dreamplace_path": "",
        "tritonroute_binary": "TritonRoute",
        "opensta_binary": "sta",
    },
    "rl_agent": {
        "state_dim": 12,
        "action_dim": 17,
        "learning_rate": 0.0001,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 1000,
        "replay_buffer_size": 10000,
        "batch_size": 64,
        "target_network_update_freq": 10,
        "device": "auto",
        "enable_amp": False,
        "enable_torch_compile": False,
        "seed": 42,
    },
    "training": {
        "max_episodes": 50,
        "max_steps_per_episode": 50,
        "save_checkpoint_every": 10,
        "checkpoint_dir": "data/checkpoints/",
        "seed": 42,
        "offline": False,
    },
    "design_goals": {
        "performance": 1.0,
        "power": 0.8,
        "area": 0.6,
    },
    "logging": {
        "level": "INFO",
        "log_dir": "logs/",
        "log_to_file": True,
        "log_to_console": True,
    },
    "environment": {
        "max_optimization_iterations": 50,
        "convergence_threshold": 0.01,
    },
}


def default_config_path() -> Path:
    """Return the default YAML config path inside the repository."""
    return repo_root() / "configs" / "default_config.yaml"


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(config_path: Optional[PathLike] = None) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.

    Missing files raise ``FileNotFoundError``. Empty files fall back to defaults.
    Relative paths are resolved against the repository root when the given path
    is not found in the current working directory.

    Args:
        config_path: Path to config file (default: configs/default_config.yaml)

    Returns:
        Configuration dictionary merged onto built-in defaults.
    """
    if config_path is None:
        resolved = default_config_path()
    else:
        candidate = Path(str(config_path)).expanduser()
        if candidate.exists():
            resolved = candidate
        else:
            alt = resolve_path(candidate)
            resolved = alt if alt is not None else candidate

    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    try:
        with open(resolved, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in config file {resolved}: {exc}") from exc

    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file {resolved} must contain a mapping, got {type(loaded).__name__}")

    config = _deep_merge(_DEFAULT_CONFIG, _expand_env(loaded))
    config["_config_path"] = str(resolved)
    return config


def save_config(config: Dict[str, Any], config_path: PathLike) -> None:
    """
    Save configuration to a YAML file.

    Args:
        config: Configuration dictionary
        config_path: Path to save config
    """
    path = Path(config_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in config.items() if not str(k).startswith("_")}
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(serializable, handle, default_flow_style=False, sort_keys=False)
