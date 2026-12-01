"""Keep-best search over bounded weight edits, persisted in a directory.

State layout::

    <state_dir>/parent.pt   frozen parent weights (the reference for caps)
    <state_dir>/best.pt     best weights found so far (parent on init)
    <state_dir>/state.json  budget, caps, seed, best objective/scores, history

Every candidate is checked with :func:`wsp.edits.apply_ops` against the
parent before it is scored; rejected candidates cost no budget, skipped ones
are recorded once the budget is exhausted.  ``state.json`` is rewritten
atomically after every candidate so a crash leaves a consistent directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import torch

from wsp.edits import Caps, apply_ops

__all__ = ["init", "propose", "status", "best"]

Scorer = Callable[[dict[str, torch.Tensor]], Mapping[str, float]]

_PARENT = "parent.pt"
_BEST = "best.pt"
_STATE = "state.json"


# --------------------------------------------------------------------------- #
# io helpers


def _state_path(state_dir: str | os.PathLike[str]) -> Path:
    return Path(state_dir) / _STATE


def _write_state(path: Path, state: Mapping[str, Any]) -> None:
    """Write ``state`` to ``path`` atomically (tmp file + os.replace)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _read_state(state_dir: str | os.PathLike[str]) -> dict[str, Any]:
    with open(_state_path(state_dir), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _save(path: Path, tensors: Mapping[str, torch.Tensor]) -> None:
    torch.save({name: t.detach().clone() for name, t in tensors.items()}, path)


def _load(path: Path) -> dict[str, torch.Tensor]:
    data = torch.load(path, map_location="cpu")
    return {name: t for name, t in data.items()}


def _clones(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: t.detach().clone() for name, t in tensors.items()}


def _caps_dict(caps: Caps | Mapping[str, Any]) -> dict[str, float]:
    if isinstance(caps, Caps):
        return caps.as_dict()
    return Caps.from_dict(caps).as_dict()


def _objective(scores: Mapping[str, float]) -> float:
    values = [float(v) for v in scores.values()]
    if not values:
        return 0.0
    return sum(values) / len(values)


def _score(scorer: Scorer, tensors: Mapping[str, torch.Tensor]) -> dict[str, float]:
    raw = scorer(_clones(tensors))
    if not isinstance(raw, Mapping):
        raise TypeError("scorer must return a mapping of name -> score")
    return {str(k): float(v) for k, v in raw.items()}


def _candidate_ops(candidate: Any) -> Any:
    if isinstance(candidate, Mapping):
        return candidate["ops"] if "ops" in candidate else [candidate]
    return candidate


# --------------------------------------------------------------------------- #
# api


def init(state_dir: str | os.PathLike[str], parent: Mapping[str, torch.Tensor],
         budget: int, caps: Caps | Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Create the state directory; raise ``FileExistsError`` if already set up."""
    directory = Path(state_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = _state_path(directory)
    if path.exists():
        raise FileExistsError(str(path))
    tensors = _clones(parent)
    _save(directory / _PARENT, tensors)
    _save(directory / _BEST, tensors)
    state = {
        "budget_left": int(budget),
        "caps": _caps_dict(caps),
        "seed": seed,
        "best_objective": None,
        "best_scores": None,
        "n_scored": 0,
        "history": [],
    }
    _write_state(path, state)
    return state


def propose(state_dir: str | os.PathLike[str],
            candidates: Iterable[Mapping[str, Any]],
            scorer: Scorer) -> list[dict[str, Any]]:
    """Score ``candidates`` in order, keeping the best; returns their records."""
    directory = Path(state_dir)
    path = _state_path(directory)
    state = _read_state(directory)
    caps = Caps.from_dict(state["caps"])
    parent = _load(directory / _PARENT)
    best_tensors = _load(directory / _BEST)

    if state["best_objective"] is None:
        # Baseline costs no budget and seeds the best weights with the parent.
        scores = _score(scorer, parent)
        state["best_objective"] = _objective(scores)
        state["best_scores"] = scores
        best_tensors = _clones(parent)
        _save(directory / _BEST, best_tensors)
        _write_state(path, state)

    records: list[dict[str, Any]] = []
    for candidate in candidates:
        if int(state["budget_left"]) <= 0:
            record: dict[str, Any] = {"status": "skipped"}
        else:
            try:
                new_tensors, report = apply_ops(
                    best_tensors, parent, _candidate_ops(candidate), caps)
            except ValueError as exc:
                record = {"status": "rejected", "error": str(exc)}
            else:
                scores = _score(scorer, new_tensors)
                objective = _objective(scores)
                improved = objective > float(state["best_objective"])
                state["budget_left"] = int(state["budget_left"]) - 1
                state["n_scored"] = int(state["n_scored"]) + 1
                record = {
                    "status": "scored",
                    "scores": scores,
                    "objective": objective,
                    "improved": improved,
                    "report": report,
                }
                if improved:
                    best_tensors = new_tensors
                    _save(directory / _BEST, best_tensors)
                    state["best_objective"] = objective
                    state["best_scores"] = scores
        records.append(record)
        state["history"].append(record)
        _write_state(path, state)
    return records


def status(state_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """The persisted ``state.json`` content."""
    return _read_state(state_dir)


def best(state_dir: str | os.PathLike[str]) -> dict[str, torch.Tensor]:
    """Fresh copies of the best weights found so far."""
    return _clones(_load(Path(state_dir) / _BEST))
