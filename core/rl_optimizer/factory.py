"""Factory helpers for constructing RL environments."""

from __future__ import annotations

from typing import Dict, Optional

from core.rl_optimizer.environment import ChipDesignEnv
from core.rl_optimizer.surrogate import seed_design_metrics
from core.simulation_engine.mock import MockSimulationEngine
from core.world_model import WorldModel
from core.world_model.design_state import DesignState


DEFAULT_GOALS = {"performance": 1.0, "power": 0.8, "area": 0.6}


def make_offline_env(
    project_name: str = "offline_design",
    design_goals: Optional[Dict[str, float]] = None,
    max_steps: int = 32,
    seed: Optional[int] = 42,
) -> ChipDesignEnv:
    """
    Build a ChipDesignEnv backed by the mock EDA engine and surrogate PPA model.

    This path does not require Yosys, DREAMPlace, CUDA, or Ollama.
    """
    design_state = DesignState(project_name=project_name)
    seed_design_metrics(design_state)
    env = ChipDesignEnv(
        design_state=design_state,
        simulation_engine=MockSimulationEngine(),
        world_model=WorldModel(),
        design_goals=design_goals or dict(DEFAULT_GOALS),
        max_steps=max_steps,
        seed=seed,
    )
    env.reset(seed=seed)
    return env
