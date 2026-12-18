"""Block-length schedule and resctrl counter summaries for cache experiments."""

from __future__ import annotations

import random

GAMMAS = {"target": 0, "g2": 2, "g4": 4, "g6": 6}
REPEATS = 5


def plan(rows, seed=1234):
    """Yield (repeat, arm, gamma, items) with shuffled arms and prompts."""
    rng = random.Random(seed)
    base = list(rows)
    arms = list(GAMMAS)
    for repeat in range(REPEATS):
        items = base.copy()
        order = arms.copy()
        rng.shuffle(items)
        rng.shuffle(order)
        for arm in order:
            yield repeat, arm, GAMMAS[arm], items.copy()


def _boundary(row, name):
    side = row.get(name)
    if not isinstance(side, dict):
        return None
    value = side.get("mbm_llc")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in value):
        return None
    return value


def summarize_counters(rows):
    """Summarize valid warm requests, counting excluded rows as missing."""
    valid = 0
    missing = 0
    total_mbm = 0
    total_tokens = 0
    total_end_llc = 0

    for row in rows:
        before = _boundary(row, "before")
        after = _boundary(row, "after")
        tokens = row.get("tokens")
        if (before is None or after is None
                or not isinstance(tokens, list) or not tokens
                or after[0] < before[0]):
            missing += 1
            continue
        valid += 1
        total_mbm += after[0] - before[0]
        total_tokens += len(tokens)
        total_end_llc += after[1]

    if not valid:
        return {
            "valid_requests": 0,
            "missing_requests": missing,
            "mbm_bytes_per_token": None,
            "mean_end_llc_bytes": None,
        }
    return {
        "valid_requests": valid,
        "missing_requests": missing,
        "mbm_bytes_per_token": total_mbm / total_tokens,
        "mean_end_llc_bytes": total_end_llc / valid,
    }
