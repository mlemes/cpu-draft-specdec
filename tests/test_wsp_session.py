"""Unit tests for src/wsp/edits.py and src/wsp/session.py."""

from __future__ import annotations

import json
import math
import random

import pytest

torch = pytest.importorskip("torch")

from wsp.edits import Caps, apply_ops, random_ops  # noqa: E402
from wsp import session  # noqa: E402


def _parent() -> dict[str, torch.Tensor]:
    return {
        "w": torch.arange(20, dtype=torch.float32).reshape(4, 5) * 0.5,
        "b": torch.tensor([0.25, -0.5, 1.0], dtype=torch.float32),
    }


def _copy(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in tensors.items()}


# --------------------------------------------------------------------------- #
# apply_ops


def test_scale_rows_then_report() -> None:
    parent = _parent()
    current = _copy(parent)
    caps = Caps(max_frac=0.5, max_rms_mult=10.0)
    new, report = apply_ops(
        current, parent,
        [{"op": "scale", "tensor": "w", "rows": [0, 2], "cols": None, "factor": 2.0}],
        caps,
    )
    assert torch.allclose(new["w"][0:2], parent["w"][0:2] * 2)
    assert torch.equal(new["w"][2:], parent["w"][2:])
    assert report["changed"] == 9  # w[0, 0] is zero, 0 * 2 == 0
    assert report["changed_frac"] == pytest.approx(9 / 23)
    expected = (parent["w"][0:2] * 2 - parent["w"][0:2]).abs().max().item()
    rms = parent["w"].pow(2).mean().sqrt().item()
    assert report["max_rms_ratio"] == pytest.approx(expected / rms, rel=1e-6)
    # neither input was mutated
    for name in parent:
        assert torch.equal(current[name], parent[name])


def test_add_and_set_and_reset() -> None:
    parent = _parent()
    caps = Caps(max_frac=1.0, max_rms_mult=10.0)
    new, report = apply_ops(
        parent, parent,
        [
            {"op": "add", "tensor": "b", "rows": [0, 2], "cols": None, "value": 0.5},
            {"op": "set", "tensor": "w",
             "index": [[0, 0], [1, 2]], "values": [9.0, 8.0]},
        ],
        caps,
    )
    assert new["b"][0].item() == pytest.approx(0.75)
    assert new["b"][1].item() == pytest.approx(0.0)
    assert new["b"][2].item() == pytest.approx(1.0)
    assert new["w"][0, 0].item() == pytest.approx(9.0)
    assert new["w"][1, 2].item() == pytest.approx(8.0)
    assert report["changed"] == 4

    new, report = apply_ops(
        parent, parent,
        [
            {"op": "add", "tensor": "b", "rows": None, "cols": None, "value": 3.0},
            {"op": "reset", "tensor": "b", "rows": [0, 2], "cols": None},
        ],
        caps,
    )
    assert torch.equal(new["b"][0:2], parent["b"][0:2])
    assert new["b"][2].item() == pytest.approx(4.0)
    assert report["changed"] == 1


@pytest.mark.parametrize(
    "ops",
    [
        [{"op": "nope", "tensor": "w"}],
        [{"op": "scale", "tensor": "missing", "factor": 1.0}],
        [{"op": "scale", "tensor": "w", "rows": [3, 5], "factor": 1.0}],
        [{"op": "scale", "tensor": "w", "rows": [-1, 2], "factor": 1.0}],
        [{"op": "scale", "tensor": "w", "rows": [1, 1], "factor": 1.0}],
        [{"op": "scale", "tensor": "w", "rows": [1], "factor": 1.0}],
        [{"op": "scale", "tensor": "w", "rows": [1.0, 2.0], "factor": 1.0}],
        [{"op": "scale", "tensor": "w", "factor": float("nan")}],
        [{"op": "add", "tensor": "b", "value": float("inf")}],
        [{"op": "scale", "tensor": "b", "cols": [0, 1], "factor": 1.0}],
        [{"op": "set", "tensor": "b", "index": [[0], [1]], "values": [1.0]}],
        [{"op": "set", "tensor": "b", "index": [[0, 1]], "values": [1.0]}],
        [{"op": "set", "tensor": "w", "index": [[0, 9]], "values": [1.0]}],
        [
            {"op": "set", "tensor": "w",
             "index": [[i % 4, 0] for i in range(1001)],
             "values": [1.0] * 1001},
        ],
    ],
)
def test_rejects_bad_ops(ops: list[dict]) -> None:
    parent = _parent()
    with pytest.raises(ValueError):
        apply_ops(parent, parent, ops, Caps(max_frac=1.0, max_rms_mult=100.0))


def test_rejects_cap_breaches() -> None:
    parent = _parent()
    with pytest.raises(ValueError):
        apply_ops(parent, parent, [{"op": "add", "tensor": "w", "value": 1.0}],
                  Caps(max_frac=0.01))
    with pytest.raises(ValueError):
        apply_ops(parent, parent, [{"op": "add", "tensor": "w", "value": 100.0}],
                  Caps(max_frac=1.0, max_rms_mult=1.0))


# --------------------------------------------------------------------------- #
# random_ops


@pytest.mark.parametrize("max_frac", [0.01, 0.1, 0.5, 1.0])
def test_random_ops_always_pass_caps(max_frac: float) -> None:
    for seed in range(5):
        rng = random.Random(seed)
        parent = _parent()
        caps = Caps(max_frac=max_frac, max_rms_mult=1.5)
        ops = random_ops(parent, rng, 6, caps)
        assert len(ops) == 6
        json.dumps(ops)  # JSON-serialisable
        _new, report = apply_ops(parent, parent, ops, caps)
        assert report["changed_frac"] <= caps.max_frac
        assert report["max_rms_ratio"] <= caps.max_rms_mult


def test_random_ops_deterministic() -> None:
    parent = _parent()
    caps = Caps(max_frac=0.2, max_rms_mult=2.0)
    a = random_ops(parent, random.Random(3), 4, caps)
    b = random_ops(parent, random.Random(3), 4, caps)
    assert a == b
    assert random_ops(parent, random.Random(3), 0, caps) == []


# --------------------------------------------------------------------------- #
# session


def _scorer(tensors: dict[str, torch.Tensor]) -> dict[str, float]:
    return {"left": tensors["b"][0].item(), "right": 1.0}


def _cand(value: float) -> dict:
    return {"ops": [{"op": "add", "tensor": "b", "rows": [0, 1], "value": value}]}


def test_init_writes_state(tmp_path) -> None:
    run = tmp_path / "run"
    parent = _parent()
    state = session.init(run, parent, 5, Caps(max_frac=0.5, max_rms_mult=5.0), 7)
    assert state["budget_left"] == 5
    assert state["seed"] == 7
    assert state["best_objective"] is None and state["history"] == []
    assert (run / "parent.pt").exists() and (run / "best.pt").exists()
    assert json.loads((run / "state.json").read_text())["caps"]["max_frac"] == 0.5
    with pytest.raises(FileExistsError):
        session.init(run, parent, 5, Caps(), 7)
    # the stored parent is a copy: mutating the caller's tensor changes nothing
    parent["b"][0] = 123.0
    assert session.status(run)["budget_left"] == 5
    assert session.best(run)["b"][0].item() == pytest.approx(0.25)


def test_propose_budget_rejection_and_best(tmp_path) -> None:
    run = tmp_path / "run"
    parent = _parent()
    caps = Caps(max_frac=0.5, max_rms_mult=5.0)
    session.init(run, parent, 2, caps, 1)
    calls: list[dict[str, torch.Tensor]] = []

    def scorer(tensors):
        calls.append(tensors)
        return _scorer(tensors)

    records = session.propose(
        run,
        [
            {"ops": [{"op": "nope", "tensor": "b"}]},
            _cand(0.2),
            _cand(0.0),  # no-op candidate ties the best, so not an improvement
            _cand(0.4),  # budget exhausted by now
        ],
        scorer,
    )
    assert [r["status"] for r in records] == ["rejected", "scored", "scored", "skipped"]
    assert len(calls) == 3  # parent baseline + two scored candidates
    assert torch.equal(calls[0]["b"], parent["b"])  # baseline is the parent
    assert records[0]["error"].startswith("unknown op")
    assert records[1]["improved"] is True
    assert records[1]["objective"] == pytest.approx((0.45 + 1.0) / 2)
    assert "changed" in records[1]["report"]
    assert records[2]["improved"] is False

    state = session.status(run)
    assert state["budget_left"] == 0 and state["n_scored"] == 2
    assert len(state["history"]) == 4
    assert state["best_objective"] == pytest.approx(records[1]["objective"])
    assert not (run / "state.json.tmp").exists()

    best = session.best(run)
    assert best["b"][0].item() == pytest.approx(0.45)
    best["b"][0] = -1.0
    assert session.best(run)["b"][0].item() == pytest.approx(0.45)

    # later calls still report the baseline-free budget as exhausted
    assert session.propose(run, [_cand(1.0)], scorer) == [{"status": "skipped"}]


def test_propose_rejects_over_caps_without_spending(tmp_path) -> None:
    run = tmp_path / "run"
    parent = _parent()
    session.init(run, parent, 1, Caps(max_frac=0.01, max_rms_mult=1.0), 0)
    records = session.propose(run, [_cand(5.0)], _scorer)
    assert records[0]["status"] == "rejected"
    assert session.status(run)["budget_left"] == 1
    assert session.status(run)["n_scored"] == 0
