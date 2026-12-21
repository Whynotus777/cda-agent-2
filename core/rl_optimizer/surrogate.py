"""
Deterministic surrogate PPA dynamics for offline RL.

The surrogate lets the DQN/PPO loop train and evaluate without commercial or
GPU EDA tools. Effects are action-specific, clamped, and optionally noised
with the environment RNG so a fixed seed is reproducible.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from core.world_model.design_state import DesignStage


def seed_design_metrics(design_state, noise: float = 0.0, rng: Optional[np.random.Generator] = None) -> None:
    """Install a realistic pre-optimization starting point on ``design_state``."""
    rng = rng or np.random.default_rng(0)
    jitter = (lambda scale: float(rng.normal(0.0, scale)) if noise else 0.0)

    design_state.process_node = design_state.process_node or "7nm"
    design_state.clock_period = design_state.clock_period or 10.0
    design_state.netlist_file = design_state.netlist_file or "offline_netlist.v"
    design_state.def_file = design_state.def_file or "offline_floorplan.def"
    design_state.update_stage(DesignStage.SYNTHESIZED)
    design_state.update_metrics(
        {
            "timing": {
                "wns": -0.40 + jitter(0.01 * noise),
                "tns": -1.80,
                "setup_violations": 4,
                "hold_violations": 1,
            },
            "power": {
                "total_power": 180.0 + jitter(1.0 * noise),
                "dynamic_power": 130.0,
                "static_power": 50.0,
            },
            "area": {
                "total_area": 120000.0,
                "cell_area": 98000.0,
                "utilization": 0.52,
            },
            "routing": {
                "total_wirelength": 8500.0,
                "drc_violations": 3,
                "congestion_overflow": 0.12,
            },
        }
    )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def apply_surrogate_action(design_state, action: int, rng: Optional[np.random.Generator] = None) -> None:
    """Apply a deterministic PPA update for ``action`` and refresh scores."""
    rng = rng or np.random.default_rng()
    metrics = design_state.metrics

    wns = metrics.timing.worst_negative_slack if metrics.timing.worst_negative_slack is not None else -0.4
    setup = metrics.timing.setup_violations
    hold = metrics.timing.hold_violations
    power = metrics.power.total_power if metrics.power.total_power is not None else 180.0
    dynamic = metrics.power.dynamic_power if metrics.power.dynamic_power is not None else 130.0
    static = metrics.power.static_power if metrics.power.static_power is not None else 50.0
    util = metrics.area.utilization if metrics.area.utilization is not None else 0.52
    area = metrics.area.total_area if metrics.area.total_area is not None else 120000.0
    wirelength = metrics.routing.total_wirelength if metrics.routing.total_wirelength is not None else 8500.0
    drc = metrics.routing.drc_violations

    action = int(action)
    noise = float(rng.normal(0.0, 0.002))

    if action == 0:  # INCREASE_DENSITY
        util += 0.04
        wirelength -= 180
        power += 3
        area -= 800
    elif action == 1:  # DECREASE_DENSITY
        util -= 0.04
        wirelength += 140
        drc = max(0, drc - 1)
    elif action == 2:  # OPTIMIZE_WIRELENGTH
        wirelength -= 420
        wns += 0.03
        power -= 2
    elif action == 3:  # OPTIMIZE_ROUTABILITY
        drc = max(0, drc - 1)
        wirelength += 80
        wns += 0.01
    elif action == 4:  # OPTIMIZE_DENSITY_BALANCE
        util += 0.5 * (0.70 - util)
    elif action == 5:  # UPSIZE_CRITICAL_CELLS
        wns += 0.12
        setup = max(0, setup - 1)
        power += 8
        area += 1800
        dynamic += 6
    elif action == 6:  # DOWNSIZE_NON_CRITICAL_CELLS
        power -= 10
        dynamic -= 8
        wns -= 0.04
        area -= 1400
    elif action == 7:  # BUFFER_CRITICAL_PATHS
        wns += 0.08
        setup = max(0, setup - 1)
        power += 4
        area += 900
    elif action == 8:  # OPTIMIZE_CLOCK_TREE
        wns += 0.05
        hold = max(0, hold - 1)
        power += 2
    elif action == 9:  # REDUCE_SWITCHING_POWER
        power -= 6
        dynamic -= 6
    elif action == 10:  # USE_LOW_POWER_CELLS
        power -= 12
        static -= 4
        wns -= 0.06
    elif action == 11:  # RERUN_PLACEMENT
        wirelength -= 90
        util += 0.01
        design_state.update_stage(DesignStage.PLACED)
    elif action == 12:  # RERUN_ROUTING
        drc = max(0, drc - 1)
        wirelength -= 60
        design_state.update_stage(DesignStage.ROUTED)
    elif action == 13:  # INCREMENTAL_OPTIMIZATION
        wns += 0.04
        power -= 2
        setup = max(0, setup - 1) if wns > -0.1 else setup
    elif action == 14:  # ADJUST_ASPECT_RATIO
        util += 0.015
        wirelength -= 50
    elif action == 15:  # MOVE_MACROS
        wirelength -= 110
        wns += 0.02
    elif action == 16:  # NO_OP
        pass
    else:
        raise ValueError(f"Unknown action index: {action}")

    wns = _clamp(wns + noise, -2.0, 1.0)
    util = _clamp(util, 0.30, 0.95)
    power = _clamp(power, 40.0, 400.0)
    dynamic = _clamp(dynamic, 10.0, 350.0)
    static = _clamp(static, 5.0, 120.0)
    area = _clamp(area, 40000.0, 250000.0)
    wirelength = _clamp(wirelength, 1000.0, 20000.0)

    design_state.update_metrics(
        {
            "timing": {
                "wns": wns,
                "tns": min(0.0, wns * max(setup, 1)),
                "setup_violations": int(setup),
                "hold_violations": int(hold),
            },
            "power": {
                "total_power": power,
                "dynamic_power": dynamic,
                "static_power": static,
            },
            "area": {
                "total_area": area,
                "utilization": util,
            },
            "routing": {
                "total_wirelength": wirelength,
                "drc_violations": int(drc),
            },
        }
    )

    timing_clean = wns >= 0 and setup == 0 and hold == 0
    if timing_clean and drc == 0:
        design_state.update_stage(DesignStage.VERIFIED)
    elif design_state.stage == DesignStage.SYNTHESIZED:
        design_state.update_stage(DesignStage.OPTIMIZED)
