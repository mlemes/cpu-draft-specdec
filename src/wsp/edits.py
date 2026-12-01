"""Bounded weight edits (weight-space perturbation ops) with caps.

A *op* is a small JSON-serialisable dictionary that edits a slice of one
tensor.  ``apply_ops`` applies a list of ops in order to a clone of the
current weights and reports how far the result moved away from the parent
weights.  ``Caps`` keeps a single proposal from moving too many coordinates
or too far in RMS terms; ``random_ops`` builds ops that are guaranteed to
satisfy those caps when applied to the parent.

The module deliberately avoids importing a tensor framework at module level:
the few primitives it needs (``clone``, basic slicing, element-wise
arithmetic, ``abs``, ``sum``, ``numel``, ``shape``) are shared by torch and
numpy tensors, so both work unchanged.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = [
    "Caps",
    "apply_ops",
    "random_ops",
    "MAX_SET_ENTRIES",
    "OPS",
]

#: Upper bound on the number of entries in a single ``set`` op.
MAX_SET_ENTRIES = 1000

#: Every op name understood by :func:`apply_ops`.
OPS = ("scale", "add", "set", "reset")

#: RMS floor, keeps the ratio finite for all-zero tensors.
_RMS_FLOOR = 1e-12


@dataclass
class Caps:
    """Budget for one proposal: coordinate fraction and RMS displacement."""

    max_frac: float = 0.01
    max_rms_mult: float = 3.0

    def as_dict(self) -> dict[str, float]:
        return {"max_frac": float(self.max_frac),
                "max_rms_mult": float(self.max_rms_mult)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Caps":
        if not isinstance(data, Mapping) and hasattr(data, "max_frac"):
            # A Caps instance, possibly from another import path of this module.
            return cls(max_frac=float(data.max_frac), max_rms_mult=float(data.max_rms_mult))
        return cls(max_frac=float(data.get("max_frac", 0.01)),
                   max_rms_mult=float(data.get("max_rms_mult", 3.0)))


# --------------------------------------------------------------------------- #
# small tensor helpers (framework agnostic)


def _numel(t) -> int:
    numel = getattr(t, "numel", None)
    if callable(numel):
        return int(numel())
    shape = getattr(t, "shape", None)
    if shape is not None:
        n = 1
        for d in shape:
            n *= int(d)
        return n
    try:
        return len(t)
    except TypeError:  # pragma: no cover - scalar without numel/shape
        return 1


def _shape(t) -> tuple[int, ...]:
    shape = getattr(t, "shape", None)
    if shape is None:
        try:
            return (len(t),)
        except TypeError:  # pragma: no cover
            return (1,)
    return tuple(int(d) for d in shape)


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _as_number(x: Any, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{what} must be a number, got {x!r}")
    value = float(x)
    if not math.isfinite(value):
        raise ValueError(f"{what} must be finite, got {x!r}")
    return value


def _slice_bounds(raw: Any, dim: int, what: str) -> tuple[int, int]:
    if raw is None:
        return 0, dim
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{what} must be a pair of ints or null, got {raw!r}")
    if len(raw) != 2 or not (_is_int(raw[0]) and _is_int(raw[1])):
        raise ValueError(f"{what} must be exactly two ints, got {raw!r}")
    lo, hi = int(raw[0]), int(raw[1])
    if lo < 0 or hi > dim:
        raise ValueError(f"{what} {raw!r} out of bounds for dimension of size {dim}")
    if lo >= hi:
        raise ValueError(f"{what} {raw!r} is empty")
    return lo, hi


def _rms(t) -> float:
    """Root-mean-square of a tensor, with a floor so ratios stay finite."""
    n = _numel(t)
    if n <= 0:
        return _RMS_FLOOR
    try:
        total = float((t * t).sum())
    except Exception:  # pragma: no cover - exotic dtypes
        return _RMS_FLOOR
    value = math.sqrt(max(total, 0.0) / n)
    if not math.isfinite(value):
        return _RMS_FLOOR
    return max(value, _RMS_FLOOR)


def _max_abs(t) -> float:
    if _numel(t) == 0:
        return 0.0
    return float(t.abs().max())


def _count_changed(new, parent) -> int:
    return int(((new - parent) != 0).sum())


def _max_abs_diff(new, parent) -> float:
    if _numel(parent) == 0:
        return 0.0
    return float((new - parent).abs().max())


# --------------------------------------------------------------------------- #
# validation


def _require_tensor_name(op: Mapping[str, Any], parent: Mapping[str, Any]) -> str:
    name = op.get("tensor")
    if not isinstance(name, str):
        raise ValueError(f"op tensor must be a string, got {name!r}")
    if name not in parent:
        raise ValueError(f"unknown tensor {name!r}")
    return name


def _region(op: Mapping[str, Any], shape: tuple[int, ...], name: str) -> tuple:
    """Translate rows/cols of an op into an index tuple for ``t``."""
    if not shape:
        raise ValueError(f"tensor {name!r} has no dimensions")
    r0, r1 = _slice_bounds(op.get("rows"), shape[0], "rows")
    cols = op.get("cols")
    if len(shape) == 1:
        if cols is not None:
            raise ValueError(f"cols must be null for 1-D tensor {name!r}")
        return (slice(r0, r1),)
    if cols is None and len(shape) > 2:
        return (slice(r0, r1),)
    c0, c1 = _slice_bounds(cols, shape[1], "cols")
    if len(shape) > 2:
        raise ValueError(f"cols is not supported for rank-{len(shape)} tensor {name!r}")
    return (slice(r0, r1), slice(c0, c1))


# --------------------------------------------------------------------------- #
# ops


def _apply_scale_add(t, op: Mapping[str, Any], shape: tuple[int, ...], name: str,
                     key: str) -> None:
    idx = _region(op, shape, name)
    value = _as_number(op.get(key), key)
    region = t[idx]
    if key == "factor":
        t[idx] = region * value
    else:
        t[idx] = region + value


def _apply_set(t, op: Mapping[str, Any], shape: tuple[int, ...], name: str) -> None:
    index = op.get("index")
    values = op.get("values")
    if isinstance(index, (str, bytes)) or not isinstance(index, (list, tuple)):
        raise ValueError(f"index must be a list of coordinates, got {index!r}")
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError(f"values must be a list of numbers, got {values!r}")
    if len(index) != len(values):
        raise ValueError(
            f"index/values length mismatch: {len(index)} != {len(values)}")
    if len(index) > MAX_SET_ENTRIES:
        raise ValueError(
            f"too many set entries: {len(index)} > {MAX_SET_ENTRIES}")
    arity = len(shape)
    coords: list[tuple[int, ...]] = []
    nums: list[float] = []
    for entry in index:
        if isinstance(entry, (str, bytes)) or not isinstance(entry, (list, tuple)):
            raise ValueError(f"bad index entry {entry!r}")
        if len(entry) != arity:
            raise ValueError(
                f"bad index arity for {name!r}: {list(entry)!r} needs {arity} ints")
        coord = []
        for axis, pos in enumerate(entry):
            if not _is_int(pos):
                raise ValueError(f"bad index entry {entry!r}: {pos!r} is not an int")
            if pos < 0 or pos >= shape[axis]:
                raise ValueError(
                    f"index {list(entry)!r} out of bounds on axis {axis} "
                    f"(size {shape[axis]})")
            coord.append(int(pos))
        coords.append(tuple(coord))
    for raw in values:
        nums.append(_as_number(raw, "values entry"))
    for coord, value in zip(coords, nums):
        t[coord] = value


def _apply_one(out: dict[str, Any], parent: Mapping[str, Any],
               op: Mapping[str, Any]) -> None:
    if not isinstance(op, Mapping):
        raise ValueError(f"op must be a mapping, got {op!r}")
    kind = op.get("op")
    if kind not in OPS:
        raise ValueError(f"unknown op {kind!r}")
    name = _require_tensor_name(op, parent)
    t = out[name]
    shape = _shape(t)
    if kind == "scale":
        _apply_scale_add(t, op, shape, name, "factor")
    elif kind == "add":
        _apply_scale_add(t, op, shape, name, "value")
    elif kind == "set":
        _apply_set(t, op, shape, name)
    else:  # reset
        idx = _region(op, shape, name)
        t[idx] = parent[name][idx]


def _report(new: Mapping[str, Any], parent: Mapping[str, Any]) -> dict[str, Any]:
    total = 0
    changed = 0
    max_ratio = 0.0
    for name, p in parent.items():
        n = new[name]
        total += _numel(p)
        count = _count_changed(n, p)
        changed += count
        if count:
            ratio = _max_abs_diff(n, p) / _rms(p)
            if ratio > max_ratio:
                max_ratio = ratio
    frac = float(changed) / total if total else 0.0
    return {"changed": int(changed), "changed_frac": frac,
            "max_rms_ratio": float(max_ratio)}


def apply_ops(current: Mapping[str, Any], parent: Mapping[str, Any],
              ops: Iterable[Mapping[str, Any]], caps: Caps
              ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply ``ops`` in order to a clone of ``current`` and measure the result.

    Neither ``current`` nor ``parent`` is mutated.  Returns the new tensor
    mapping and a report measured against ``parent`` over all its tensors.
    Raises ``ValueError`` for malformed ops or when the caps are exceeded.
    """
    if not isinstance(ops, (list, tuple)):
        raise ValueError(f"ops must be a list, got {type(ops).__name__}")
    missing = [name for name in parent if name not in current]
    if missing:
        raise ValueError(f"current is missing tensors: {sorted(missing)}")
    out = {name: t.clone() for name, t in current.items()}
    for op in ops:
        _apply_one(out, parent, op)

    report = _report(out, parent)
    if report["changed_frac"] > caps.max_frac:
        raise ValueError(
            f"changed_frac {report['changed_frac']:.6g} "
            f"exceeds cap {caps.max_frac:.6g}")
    if report["max_rms_ratio"] > caps.max_rms_mult:
        raise ValueError(
            f"max_rms_ratio {report['max_rms_ratio']:.6g} exceeds cap "
            f"{caps.max_rms_mult:.6g}")
    return out, report


# --------------------------------------------------------------------------- #
# random proposal generation


def _rand_slice(rng: random.Random, shape: tuple[int, ...],
                budget: int) -> tuple[list[int], list[int] | None]:
    """A slice holding at most ``budget`` coordinates."""
    r0 = rng.randrange(shape[0])
    rlen = rng.randint(1, min(shape[0] - r0, max(1, budget)))
    rows = [r0, r0 + rlen]
    if len(shape) == 1:
        return rows, None
    cols_budget = max(1, budget // rlen)
    c0 = rng.randrange(shape[1])
    clen = rng.randint(1, min(shape[1] - c0, cols_budget))
    return rows, [c0, c0 + clen]


def _noop_scale(name: str) -> dict[str, Any]:
    return {"op": "scale", "tensor": name, "rows": None, "cols": None, "factor": 1.0}


def _random_scale(rng: random.Random, name: str, t, shape: tuple[int, ...],
                  budget: int, max_delta: float) -> dict[str, Any]:
    rows, cols = _rand_slice(rng, shape, budget)
    idx: tuple = (slice(rows[0], rows[1]),) if cols is None else (
        slice(rows[0], rows[1]), slice(cols[0], cols[1]))
    scale = _max_abs(t[idx])
    if scale <= 0.0 or max_delta <= 0.0:
        return {"op": "scale", "tensor": name, "rows": rows, "cols": cols,
                "factor": 1.0}
    limit = min(max_delta, 0.5 * scale)
    delta = rng.uniform(0.1, 1.0) * limit
    sign = -1.0 if rng.random() < 0.5 else 1.0
    factor = 1.0 + sign * delta / scale
    if not math.isfinite(factor):  # pragma: no cover - defensive
        factor = 1.0
    return {"op": "scale", "tensor": name, "rows": rows, "cols": cols,
            "factor": factor}


def _random_add(rng: random.Random, name: str, shape: tuple[int, ...],
                budget: int, max_delta: float) -> dict[str, Any]:
    rows, cols = _rand_slice(rng, shape, budget)
    if max_delta <= 0.0:
        value = 0.0
    else:
        sign = -1.0 if rng.random() < 0.5 else 1.0
        value = sign * rng.uniform(0.1, 1.0) * max_delta
    return {"op": "add", "tensor": name, "rows": rows, "cols": cols,
            "value": value}


def _random_set(rng: random.Random, name: str, t, shape: tuple[int, ...],
                budget: int, max_delta: float) -> dict[str, Any]:
    count = min(MAX_SET_ENTRIES, max(1, min(budget, _numel(t))))
    index: list[list[int]] = []
    values: list[float] = []
    for _ in range(count):
        coord = [rng.randrange(dim) for dim in shape]
        base = float(t[tuple(coord)])
        if max_delta > 0.0:
            sign = -1.0 if rng.random() < 0.5 else 1.0
            value = base + sign * rng.uniform(0.1, 1.0) * max_delta
        else:
            value = base
        if not math.isfinite(value):
            value = base
        index.append(coord)
        values.append(float(value))
    return {"op": "set", "tensor": name, "index": index, "values": values}


def random_ops(parent: Mapping[str, Any], rng: random.Random, n_ops: int,
               caps: Caps) -> list[dict[str, Any]]:
    """``n_ops`` random ops that always satisfy ``caps`` when applied to ``parent``.

    Each op is allotted a share of ``caps.max_frac * total`` coordinates, and
    its magnitude starts at ``0.9 * caps.max_rms_mult * rms(tensor)``.  Because
    overlapping slices and scale chains can stack, the built list is checked
    against the caps and rebuilt with halved magnitudes until it passes (or
    degrades to no-op scales).  The result is deterministic for a given ``rng``
    state; all values are plain Python ints and floats.
    """
    n_ops = int(n_ops)
    if n_ops <= 0:
        return []
    names = [name for name in sorted(parent) if _numel(parent[name]) > 0]
    if not names:
        return []
    total = sum(_numel(t) for t in parent.values())
    # Coordinates we may touch without crossing the coordinate cap.
    allowance = caps.max_frac * total
    allowed_total = int(allowance)
    if allowed_total < 1:
        # Nothing can change at all: emit ops that are no-ops but well formed.
        return [_noop_scale(names[i % len(names)]) for i in range(n_ops)]
    per_op = max(1, allowed_total // n_ops)
    # Overlapping ops and scale-then-scale chains can stack, so the analytic
    # per-op bound is only a starting point: shrink and retry until the built
    # list provably satisfies the caps on ``parent``.
    for attempt in range(8):
        ops = _build_ops(parent, names, rng, n_ops, per_op, allowed_total,
                         caps, 0.5 ** attempt)
        if _passes(parent, ops, caps):
            return ops
    return [_noop_scale(names[rng.randrange(len(names))]) for _ in range(n_ops)]


def _build_ops(parent: Mapping[str, Any], names: list[str], rng: random.Random,
               n_ops: int, per_op: int, allowed_total: int, caps: Caps,
               mag: float) -> list[dict[str, Any]]:
    remaining = allowed_total
    ops: list[dict[str, Any]] = []
    for _ in range(n_ops):
        budget = min(per_op, remaining)
        if budget < 1:
            ops.append(_noop_scale(names[rng.randrange(len(names))]))
            continue
        remaining -= budget
        name = names[rng.randrange(len(names))]
        t = parent[name]
        shape = _shape(t)
        max_delta = 0.9 * caps.max_rms_mult * _rms(t) * mag
        kinds = ("scale", "add") if len(shape) <= 2 else ("set",)
        kind = kinds[rng.randrange(len(kinds))] if len(kinds) > 1 else kinds[0]
        if kind == "scale":
            ops.append(_random_scale(rng, name, t, shape, budget, max_delta))
        elif kind == "add":
            ops.append(_random_add(rng, name, shape, budget, max_delta))
        else:
            ops.append(_random_set(rng, name, t, shape, budget, max_delta))
    return ops


def _passes(parent: Mapping[str, Any], ops: list[dict[str, Any]],
            caps: Caps) -> bool:
    """True when ``ops`` applied to ``parent`` stay inside ``caps``."""
    try:
        out = {name: t.clone() for name, t in parent.items()}
        for op in ops:
            _apply_one(out, parent, op)
        report = _report(out, parent)
    except (ValueError, TypeError, AttributeError):
        return False
    return (report["changed_frac"] <= caps.max_frac
            and report["max_rms_ratio"] <= caps.max_rms_mult)
