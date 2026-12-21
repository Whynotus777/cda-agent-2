"""PPA helpers for the Studio API.

Delay is derived from the surrogate clock period and worst negative slack:
``delay_ns = clock_period - wns``. Lower area, power, and delay are better.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional


DEFAULT_CLOCK_PERIOD_NS = 10.0


def path_delay_ns(wns: Optional[float], clock_period: float = DEFAULT_CLOCK_PERIOD_NS) -> Optional[float]:
    if wns is None:
        return None
    return float(clock_period) - float(wns)


def extract_ppa(metrics: Dict, clock_period: float = DEFAULT_CLOCK_PERIOD_NS) -> Dict[str, Optional[float]]:
    timing = metrics.get("timing") or {}
    power = metrics.get("power") or {}
    area = metrics.get("area") or {}
    wns = timing.get("wns")
    return {
        "area": None if area.get("total") is None else float(area["total"]),
        "power": None if power.get("total") is None else float(power["total"]),
        "delay": path_delay_ns(wns, clock_period),
        "wns": None if wns is None else float(wns),
        "utilization": None if area.get("utilization") is None else float(area["utilization"]),
        "stage": metrics.get("stage"),
    }


def _dominates(a: Dict, b: Dict) -> bool:
    keys = ("area", "power", "delay")
    better_or_equal = True
    strictly_better = False
    for key in keys:
        av = a.get(key)
        bv = b.get(key)
        if av is None or bv is None:
            return False
        if av > bv:
            better_or_equal = False
            break
        if av < bv:
            strictly_better = True
    return better_or_equal and strictly_better


def pareto_front(points: Iterable[Dict]) -> List[Dict]:
    """Return non-dominated points minimizing area, power, and delay."""
    items = [dict(point) for point in points]
    front: List[Dict] = []
    for i, candidate in enumerate(items):
        dominated = False
        for j, other in enumerate(items):
            if i == j:
                continue
            if _dominates(other, candidate):
                dominated = True
                break
        if not dominated:
            tagged = dict(candidate)
            tagged["pareto"] = True
            front.append(tagged)
    front.sort(key=lambda p: (p.get("area") or 0.0, p.get("power") or 0.0, p.get("delay") or 0.0))
    return front
