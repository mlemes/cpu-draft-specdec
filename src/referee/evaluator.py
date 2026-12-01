#!/usr/bin/env python3
"""Sealed ml-referee evaluator for the b11 contrast registry.

Usage::

    python evaluator.py HOLDOUT.parquet PREDICTIONS.csv

The file is copied into a sealed store and must stay self-contained: it uses
only the standard library, pyarrow and scipy, and carries its own small
prediction-cell decoder instead of importing one.

On success it writes exactly one JSON object to stdout and exits 0.  On any
invalid input it writes one short generic message to stderr, nothing to stdout,
and exits non-zero.  Token data is never echoed in an error message.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys

import pyarrow.parquet as _pq
from scipy.stats import t as _student_t

ERROR_MESSAGE = "evaluator: invalid input\n"
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")

_RETEST_ARMS = (
    "kan-bspline-n1",
    "kan-bspline-fit-n1",
    "kan-bspline-n1-p99",
    "kan-bspline-fit-n1-p99",
    "gr-kan-n1",
    "mlp-rational-n1",
)
_RETEST_CONTROLS = ("ds-fresh-n1", "mlp-silu-n1")


def _add(
    registry: dict[str, dict[str, object]],
    contrast_id: str,
    kind: str,
    cand: str,
    ref: str,
    cand_runs: tuple[int, ...],
    ref_runs: tuple[int, ...],
    alpha: float | None,
) -> None:
    registry[contrast_id] = {
        "kind": kind,
        "cand": cand,
        "ref": ref,
        "cand_runs": cand_runs,
        "ref_runs": ref_runs,
        "alpha": alpha,
    }


def _build_registry() -> dict[str, dict[str, object]]:
    registry: dict[str, dict[str, object]] = {}
    for arm in _RETEST_ARMS:
        for ctrl in _RETEST_CONTROLS:
            _add(
                registry,
                f"rt-{arm}-vs-{ctrl}",
                "paired_seed",
                arm,
                ctrl,
                (0, 1, 2),
                (0, 1, 2),
                0.05,
            )

    _add(registry, "q1-wsp-vs-rule", "fixed_parent", "kb-grid-wsp-sol", "kb-grid-rule",
         (0, 1, 2, 3, 4), (0,), 0.0125)
    _add(registry, "q1-wsp-vs-ref", "fixed_parent", "kb-grid-wsp-sol", "kb-ref",
         (0, 1, 2, 3, 4), (0,), 0.0125)
    _add(registry, "q2-kb-wsp-vs-rand", "welch", "kb-edit-wsp-sol", "kb-edit-rand",
         (0, 1, 2, 3, 4), (0, 1, 2, 3, 4), 0.0125)
    _add(registry, "q2-ds-wsp-vs-rand", "welch", "ds-edit-wsp-sol", "ds-edit-rand",
         (0, 1, 2, 3, 4), (0, 1, 2, 3, 4), 0.0125)
    _add(registry, "ed-neon-vs-sol", "welch", "kb-grid-wsp-neon", "kb-grid-wsp-sol",
         (0, 1, 2, 3, 4), (0, 1, 2, 3, 4), 0.05)
    _add(registry, "ed-opus-vs-sol", "welch", "kb-grid-wsp-opus", "kb-grid-wsp-sol",
         (0, 1, 2, 3, 4), (0, 1, 2, 3, 4), 0.05)
    _add(registry, "kd-kb", "welch", "kb-edit-wsp-sol", "kb-edit-kd",
         (0, 1, 2, 3, 4), (0, 1, 2, 3, 4), 0.05)
    _add(registry, "kd-ds", "welch", "ds-edit-wsp-sol", "ds-edit-kd",
         (0, 1, 2, 3, 4), (0, 1, 2, 3, 4), 0.05)

    _add(registry, "b10-dscont-vs-dsfresh", "descriptive", "ds-cont", "ds-fresh",
         (0,), (0,), None)
    _add(registry, "b10-kb-vs-dsfresh", "descriptive", "kan-bspline", "ds-fresh",
         (0,), (0,), None)
    _add(registry, "b10-kbfit-vs-dsfresh", "descriptive", "kan-bspline-fit", "ds-fresh",
         (0,), (0,), None)
    _add(registry, "b10-grkan-vs-mlpsilu", "paired_seed", "gr-kan-n1", "mlp-silu-n1",
         (0, 1, 2), (0, 1, 2), 0.05)

    _add(registry, "q3-a", "paired_seed", "q3-a-edit", "q3-a-parent",
         (0, 1, 2, 3, 4), (0, 1, 2, 3, 4), 0.05)
    _add(registry, "q3-b", "paired_seed", "q3-b-edit", "q3-b-parent",
         (0, 1, 2, 3, 4), (0, 1, 2, 3, 4), 0.05)
    return registry


REGISTRY: dict[str, dict[str, object]] = _build_registry()


def _fail() -> None:
    raise ValueError("invalid evaluator input")


def _expected_keys(spec: dict[str, object]) -> set[str]:
    cand = str(spec["cand"])
    ref = str(spec["ref"])
    keys = {f"{cand}@{run}" for run in spec["cand_runs"]}  # type: ignore[union-attr]
    keys.update(f"{ref}@{run}" for run in spec["ref_runs"])  # type: ignore[union-attr]
    return keys


# --- prediction-cell decoding (kept local on purpose) ----------------------

def _parse_ids(text: str) -> list[int]:
    if text == "":
        return []
    values: list[int] = []
    for token in text.split():
        if not _INT_RE.fullmatch(token):
            _fail()
        values.append(int(token))
    return values


def _check_key(key: str) -> str:
    if not key or key.count("@") != 1 or any(ch in key for ch in "|=;") or any(ch.isspace() for ch in key):
        _fail()
    arm, run = key.split("@", 1)
    if not arm or not run:
        _fail()
    if not _INT_RE.fullmatch(run):
        _fail()
    return key


def _decode_cell(cell: str) -> tuple[str, dict[str, list[int]]]:
    if not isinstance(cell, str) or "|" not in cell:
        _fail()
    contrast_id, body = cell.split("|", 1)
    if "|" in body:
        _fail()
    preds: dict[str, list[int]] = {}
    if body == "":
        return contrast_id, preds
    for part in body.split(";"):
        if part == "" or part.count("=") != 1:
            _fail()
        key, ids_text = part.split("=", 1)
        checked = _check_key(key)
        if checked in preds:
            _fail()
        preds[checked] = _parse_ids(ids_text)
    return contrast_id, preds


# --- statistics ------------------------------------------------------------

def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _variance(values: list[float]) -> float:
    mean = _mean(values)
    return math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _paired_lower(cand: list[float], ref: list[float], alpha: float) -> float:
    if len(cand) != len(ref) or len(cand) < 2:
        _fail()
    diffs = [c - r for c, r in zip(cand, ref)]
    k = len(diffs)
    mean = _mean(diffs)
    var = _variance(diffs)
    std = math.sqrt(var) if var > 0.0 else 0.0
    crit = float(_student_t.ppf(1.0 - alpha / 2.0, k - 1))
    return mean - crit * std / math.sqrt(k)


def _welch_lower(cand: list[float], ref: list[float], alpha: float) -> float:
    n1 = len(cand)
    n2 = len(ref)
    if n1 < 2 or n2 < 2:
        _fail()
    mean1 = _mean(cand)
    mean2 = _mean(ref)
    var1 = _variance(cand)
    var2 = _variance(ref)
    term1 = (var1 if var1 > 0.0 else 0.0) / n1
    term2 = (var2 if var2 > 0.0 else 0.0) / n2
    se_sq = term1 + term2
    diff = mean1 - mean2
    if se_sq <= 0.0:
        return diff
    denom = 0.0
    if term1 > 0.0:
        denom += term1 * term1 / (n1 - 1)
    if term2 > 0.0:
        denom += term2 * term2 / (n2 - 1)
    if denom <= 0.0:
        _fail()
    df = (se_sq * se_sq) / denom
    crit = float(_student_t.ppf(1.0 - alpha / 2.0, df))
    return diff - crit * math.sqrt(se_sq)


# --- input handling --------------------------------------------------------

def _read_holdout(path: str) -> tuple[list[str], list[str]]:
    table = _pq.read_table(path)
    names = set(table.column_names)
    if not {"domain", "gen_tokens"}.issubset(names):
        _fail()
    columns = table.to_pydict()
    domains_raw = columns["domain"]
    gen_raw = columns["gen_tokens"]
    if not isinstance(domains_raw, list) or not isinstance(gen_raw, list):
        _fail()
    if len(domains_raw) != len(gen_raw):
        _fail()
    domains: list[str] = []
    gens: list[str] = []
    for domain, gen in zip(domains_raw, gen_raw):
        if not isinstance(domain, str) or not isinstance(gen, str):
            _fail()
        domains.append(domain)
        gens.append(gen)
    return domains, gens


def _read_predictions(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        _fail()
    if len(rows[0]) != 1:
        _fail()
    cells: list[str] = []
    for row in rows[1:]:
        if len(row) != 1:
            _fail()
        cells.append(row[0])
    return cells


def _compute(spec: dict[str, object], rates: dict[str, float]) -> float:
    kind = spec["kind"]
    cand_arm = str(spec["cand"])
    ref_arm = str(spec["ref"])
    cand_runs = list(spec["cand_runs"])  # type: ignore[arg-type]
    ref_runs = list(spec["ref_runs"])  # type: ignore[arg-type]
    cand = [rates[f"{cand_arm}@{run}"] for run in cand_runs]
    ref = [rates[f"{ref_arm}@{run}"] for run in ref_runs]

    if kind == "paired_seed":
        return _paired_lower(cand, ref, float(spec["alpha"]))
    if kind == "fixed_parent":
        parent = ref[0]
        return _paired_lower(cand, [parent] * len(cand), float(spec["alpha"]))
    if kind == "welch":
        return _welch_lower(cand, ref, float(spec["alpha"]))
    if kind == "descriptive":
        return cand[0] - ref[0]
    _fail()
    return 0.0


def evaluate(holdout_path: str, predictions_path: str) -> tuple[float, int]:
    """Return ``(value, n)`` for the registered contrast in the predictions."""
    domains, gen_text = _read_holdout(holdout_path)
    cells = _read_predictions(predictions_path)
    n_rows = len(gen_text)
    if len(cells) != n_rows:
        _fail()
    if not any(domain == "general" for domain in domains):
        _fail()

    parsed: list[tuple[str, dict[str, list[int]]]] = []
    contrast_id: str | None = None
    expected: set[str] | None = None
    for cell in cells:
        cid, preds = _decode_cell(cell)
        if contrast_id is None:
            contrast_id = cid
            if cid not in REGISTRY:
                _fail()
            expected = _expected_keys(REGISTRY[cid])
        elif cid != contrast_id:
            _fail()
        if set(preds) != expected:
            _fail()
        parsed.append((cid, preds))

    if contrast_id is None or expected is None:
        _fail()

    # Padded positions (-1: lost to max_seq truncation) are excluded per key, as eval_alpha
    # scores only the kept positions.
    matches = {key: 0 for key in expected}
    totals = {key: 0 for key in expected}
    total = 0
    for index, ((_, preds), gen_string) in enumerate(zip(parsed, gen_text)):
        gen = _parse_ids(gen_string)
        length = len(gen)
        for ids in preds.values():
            if len(ids) != length:
                _fail()
        # Non-general rows are validated but contribute nothing to the rate.
        if domains[index] != "general":
            continue
        total += length
        for key in expected:
            pred = preds[key]
            kept = sum(1 for a in pred if a != -1)
            # Padding may only precede the kept positions.
            if any(a == -1 for a in pred[length - kept:]):
                _fail()
            totals[key] += kept
            matches[key] += sum(1 for a, b in zip(pred, gen) if a == b and a != -1)

    if total <= 0:
        _fail()
    if any(totals[key] <= 0 for key in expected):
        _fail()
    rates = {key: matches[key] / totals[key] for key in expected}
    spec = REGISTRY[contrast_id]
    value = _compute(spec, rates)
    if not math.isfinite(value):
        _fail()
    return float(value), n_rows


def main(argv: list[str] | None = None) -> int:
    args = sys.argv if argv is None else argv
    try:
        if len(args) != 3:
            _fail()
        value, n_rows = evaluate(args[1], args[2])
        payload = json.dumps({"value": value, "n": n_rows})
    except Exception:
        sys.stderr.write(ERROR_MESSAGE)
        return 1
    sys.stdout.write(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
