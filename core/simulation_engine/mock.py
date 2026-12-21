"""
Offline / mock EDA engines.

Used for tests, CI, and the reproducible RL benchmark when Yosys, DREAMPlace,
TritonRoute, or OpenSTA are not installed. Metric updates are applied by the
surrogate model in ``core.rl_optimizer.surrogate``.
"""

from __future__ import annotations

from typing import Dict, List, Optional


class MockSynthesisEngine:
    """Stand-in synthesizer that reports a tiny netlist."""

    available = True

    def synthesize(
        self,
        rtl_files: List[str],
        top_module: str,
        output_netlist: str,
        optimization_goal: str = "balanced",
    ) -> Dict:
        return {
            "success": True,
            "cell_count": 32,
            "flip_flops": 4,
            "output_netlist": output_netlist,
            "top_module": top_module,
            "optimization_goal": optimization_goal,
            "rtl_files": list(rtl_files),
        }


class MockPlacementEngine:
    """Stand-in placer that returns deterministic HPWL from target density."""

    available = True

    def place(
        self,
        netlist_file: str,
        def_file: str,
        output_def: str,
        placement_params: Optional[Dict] = None,
    ) -> Dict:
        params = placement_params or {}
        density = float(params.get("target_density", 0.7))
        hpwl = 8000.0 * (1.15 - density)
        overflow = max(0.0, density - 0.78)
        return {
            "success": True,
            "hpwl": hpwl,
            "overflow": overflow,
            "output_def": output_def,
            "netlist_file": netlist_file,
            "def_file": def_file,
        }


class MockRoutingEngine:
    available = True

    def route(self, *args, **kwargs) -> Dict:
        return {"success": True, "drc_violations": 0, "wirelength": 7200.0}


class MockTimingAnalyzer:
    available = True

    def analyze(self, *args, **kwargs) -> Dict:
        return {"success": True, "wns": 0.05, "tns": 0.0, "violations": 0}


class MockPowerAnalyzer:
    available = True

    def analyze_power(self, *args, **kwargs) -> Dict:
        return {"success": True, "total_power": 95.0}


class MockSimulationEngine:
    """Unified mock engine matching ``SimulationEngine`` attribute names."""

    is_mock = True

    def __init__(self):
        self.synthesis = MockSynthesisEngine()
        self.placement = MockPlacementEngine()
        self.routing = MockRoutingEngine()
        self.timing = MockTimingAnalyzer()
        self.power = MockPowerAnalyzer()
