"""
Simulation & Analysis Engine

Orchestrates specialized EDA tools for chip design tasks:
- Synthesis (Yosys)
- Placement (DREAMPlace)
- Routing (TritonRoute)
- Timing Analysis (OpenSTA)
- Power Analysis
"""

from .synthesis import SynthesisEngine
from .placement import PlacementEngine
from .routing import RoutingEngine
from .timing_analysis import TimingAnalyzer
from .power_analysis import PowerAnalyzer
from .mock import MockSimulationEngine


class SimulationEngine:
    """
    Unified interface to all EDA simulation tools.

    Provides easy access to synthesis, placement, routing, timing, and power analysis.
    """

    is_mock = False

    def __init__(self, allow_missing_tools: bool = True):
        """Initialize all simulation engines.

        Args:
            allow_missing_tools: If True, missing EDA binaries log a warning
                instead of aborting construction. Individual tool calls still
                fail with a clear error.
        """
        self.synthesis = SynthesisEngine(require_binary=not allow_missing_tools)
        self.placement = PlacementEngine()
        self.routing = RoutingEngine()
        self.timing = TimingAnalyzer()
        self.power = PowerAnalyzer()


__all__ = [
    'SimulationEngine',
    'MockSimulationEngine',
    'SynthesisEngine',
    'PlacementEngine',
    'RoutingEngine',
    'TimingAnalyzer',
    'PowerAnalyzer'
]
