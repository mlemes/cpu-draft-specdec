"""Pure-stdlib helpers for the student configuration sweep."""

from __future__ import annotations

import math
import random

PROFILES = (("Q8_0", 1536), ("Q6_K", 2048), ("Q4_K_M", 3072))
BUDGETS = (10000, 100000, 1000000)
LAYERS = (1, 6, 12)
SPECIALISTS = (1, 6, 12, 24)


def candidates() -> list[tuple[str, int, int, int, int, str]]:
    """Return all 270 sweep candidates in canonical sorted order."""
    out = []
    for quant, width in PROFILES:
        for budget in BUDGETS:
            for layers in LAYERS:
                for specialists in SPECIALISTS:
                    routers = ("shared",) if specialists == 1 else (
                        "cluster",
                        "neural",
                        "domain",
                    )
                    for router in routers:
                        out.append(
                            (quant, width, budget, specialists, layers, router)
                        )
    return sorted(out)


def _validate_route(route: object, prompt_id: object) -> int:
    if isinstance(route, bool) or not isinstance(route, int):
        raise ValueError(f"invalid route for {prompt_id!r}: {route!r}")
    if route < 0:
        raise ValueError(f"negative route for {prompt_id!r}: {route!r}")
    return route


def random_control(
    assignments: dict[str, int], *, seed: int
) -> dict[str, int]:
    """Permute routes across sorted prompt ids, preserving the histogram."""
    if not isinstance(assignments, dict):
        raise ValueError("assignments must be a dict")
    if not assignments:
        raise ValueError("assignments must be nonempty")
    for prompt_id, route in assignments.items():
        if not isinstance(prompt_id, str):
            raise ValueError(f"invalid prompt id: {prompt_id!r}")
        if not prompt_id.strip():
            raise ValueError(f"blank prompt id: {prompt_id!r}")
        _validate_route(route, prompt_id)
    keys = sorted(assignments)
    routes = [assignments[k] for k in keys]
    random.Random(seed).shuffle(routes)
    return dict(zip(keys, routes))


def shortlist(
    scores: dict[tuple, tuple[float, float]], n: int
) -> list[tuple]:
    """Rank candidates by score desc, latency asc, then lexicographic key."""
    if not isinstance(scores, dict):
        raise ValueError("scores must be a dict")
    if not scores:
        raise ValueError("scores must be nonempty")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    valid_keys = set(candidates())
    items = []
    for key, value in scores.items():
        if key not in valid_keys:
            raise ValueError(f"unknown candidate key: {key!r}")
        if not isinstance(value, tuple) or len(value) != 2:
            raise ValueError(f"score/latency must be a 2-tuple for {key!r}")
        score, latency = value
        for label, x in (("score", score), ("latency", latency)):
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ValueError(f"{label} must be numeric for {key!r}")
            if abs(x) > 1.7976931348623157e308 or not math.isfinite(x):
                raise ValueError(f"{label} must be finite for {key!r}")
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"score out of [0,1] for {key!r}")
        if latency <= 0:
            raise ValueError(f"latency must be positive for {key!r}")
        items.append((key, float(score), float(latency)))
    items.sort(key=lambda item: (-item[1], item[2], item[0]))
    return [item[0] for item in items[:n]]
