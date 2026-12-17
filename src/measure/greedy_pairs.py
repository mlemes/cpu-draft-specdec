"""Pair greedy decoding observations against their target-only baseline."""

from __future__ import annotations

import math

BASELINE = "none:0"
STATES = ("cold", "warm")


def _first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) == len(b):
        return None
    return min(len(a), len(b))


def _timing(row, key, positive=False):
    v = row.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{key} must be a finite number")
    if positive and v <= 0:
        raise ValueError(f"{key} must be positive")
    if v < 0:
        raise ValueError(f"{key} must not be negative")
    return float(v)


def _validate(row):
    if not isinstance(row, dict):
        raise ValueError("each row must be a dict")
    domain, prompt_id = row.get("domain"), row.get("prompt_id")
    if not isinstance(domain, str) or not isinstance(prompt_id, str):
        raise ValueError("domain and prompt_id must be strings")
    repeat, state, arm = row.get("repeat"), row.get("state"), row.get("arm")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
        raise ValueError("repeat must be a non-negative int")
    if state not in STATES:
        raise ValueError(f"invalid state: {state!r}")
    if not isinstance(arm, str) or ":" not in arm:
        raise ValueError(f"invalid arm: {arm!r}")
    name, _, gamma = arm.partition(":")
    if not name or not gamma.isdigit():
        raise ValueError(f"invalid arm: {arm!r}")

    tokens = row.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("tokens must be a non-empty list")
    if any(isinstance(t, bool) or not isinstance(t, int) for t in tokens):
        raise ValueError("tokens must contain ints")
    content = row.get("content")
    if not isinstance(content, str):
        raise ValueError("content must be a string")

    predicted_n = row.get("predicted_n")
    if (isinstance(predicted_n, bool) or not isinstance(predicted_n, int)
            or predicted_n < 2):
        raise ValueError("predicted_n must be an int >= 2")

    prompt_ms = _timing(row, "prompt_ms")
    predicted_ms = _timing(row, "predicted_ms", positive=True)
    client_ms = _timing(row, "client_ms")

    key4 = (domain, prompt_id, repeat, state)
    return {
        "key": key4 + (arm,),
        "case": key4,
        "arm": arm,
        "content": content,
        "tokens": tokens,
        "predicted_n": predicted_n,
        "server_ms": prompt_ms + predicted_ms,
        "client_ms": client_ms,
        "decode_tps": (predicted_n - 1) * 1000.0 / predicted_ms,
    }


def pair_results(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")

    cases = {}
    seen = set()
    order = []
    for raw in rows:
        r = _validate(raw)
        if r["key"] in seen:
            raise ValueError(f"duplicate key: {r['key']}")
        seen.add(r["key"])
        cases.setdefault(r["case"], {})[r["arm"]] = r
        order.append(r)

    arm_sets = {frozenset(v) for v in cases.values()}
    if len(arm_sets) != 1:
        raise ValueError("all cases must have the same arms")
    arms = next(iter(arm_sets))
    if BASELINE not in arms:
        raise ValueError("missing baseline arm none:0")
    if len(arms) < 2:
        raise ValueError("no draft arm present")

    out = []
    for r in order:
        if r["arm"] == BASELINE:
            continue
        base = cases[r["case"]][BASELINE]
        out.append({
            "domain": r["case"][0],
            "prompt_id": r["case"][1],
            "repeat": r["case"][2],
            "state": r["case"][3],
            "arm": r["arm"],
            "text_match": r["content"] == base["content"],
            "token_match": r["tokens"] == base["tokens"],
            "first_token_diff": _first_diff(r["tokens"], base["tokens"]),
            "first_char_diff": _first_diff(r["content"], base["content"]),
            "server_ms": r["server_ms"],
            "base_server_ms": base["server_ms"],
            "client_ms": r["client_ms"],
            "base_client_ms": base["client_ms"],
            "decode_tps": r["decode_tps"],
            "base_decode_tps": base["decode_tps"],
        })
    return out
