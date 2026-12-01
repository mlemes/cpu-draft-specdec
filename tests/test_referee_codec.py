"""Tests for the referee prediction codec and the sealed evaluator contract."""

from __future__ import annotations

import csv
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import pytest

# The evaluator runs in the ml-referee environment (pandas, pyarrow, scipy); skip elsewhere.
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
student_t = pytest.importorskip("scipy.stats").t

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from referee.codec import decode_row, encode_row  # noqa: E402
from referee import evaluator  # noqa: E402

EVALUATOR = SRC / "referee" / "evaluator.py"


def _ids(matches: int, length: int) -> list[int]:
    """Prediction ids that match the all-zero label in ``matches`` positions."""
    return [0] * matches + [1] * (length - matches)


def _write_holdout(path: pathlib.Path, domains: list[str], gens: list[list[int]]) -> None:
    n = len(domains)
    table = pa.table(
        {
            "prompt_id": [f"p{i}" for i in range(n)],
            "domain": domains,
            "prompt_tokens": ["1 2"] * n,
            "gen_input": ["3 4"] * n,
            "gen_tokens": [" ".join(str(tok) for tok in gen) for gen in gens],
        }
    )
    pq.write_table(table, path)


def _write_csv(path: pathlib.Path, cells: list[str], header: str = "prediction") -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([header])
        for cell in cells:
            writer.writerow([cell])


def _rows_for(cid: str, arm_counts: dict[tuple[str, int], int], length: int) -> list[dict[str, list[int]]]:
    """Build one prediction dict per holdout row; every row gets the same counts."""
    return [
        {f"{arm}@{run}": _ids(count, length) for (arm, run), count in arm_counts.items()}
    ]


class TestCodec(unittest.TestCase):
    def test_round_trip_and_sorted_keys(self) -> None:
        cid = "rt-gr-kan-n1-vs-mlp-silu-n1"
        preds = {"z@10": [1], "a@2": [], "a@1": [3, 4]}
        cell = encode_row(cid, preds)
        self.assertEqual(cell, f"{cid}|a@1=3 4;a@2=;z@10=1")
        self.assertEqual(decode_row(cell), (cid, preds))

    def test_empty_predictions(self) -> None:
        self.assertEqual(encode_row("q3-a", {}), "q3-a|")
        self.assertEqual(decode_row("q3-a|"), ("q3-a", {}))

    def test_rejects_malformed_cells(self) -> None:
        for cell in (
            "no-separator",
            "cid|a@0=1;",
            "cid|a@0=1;a@0=2",
            "cid|a@0=1,2",
            "cid|a@0=1=2",
            "cid|a@x=1",
        ):
            with self.assertRaises(ValueError):
                decode_row(cell)

    def test_rejects_invalid_encode_inputs(self) -> None:
        with self.assertRaises(ValueError):
            encode_row("a|b", {"a@0": [1]})
        with self.assertRaises(ValueError):
            encode_row("cid", {"a@0=1": [1]})
        with self.assertRaises(ValueError):
            encode_row("cid", {"a@0": ["1"]})
        with self.assertRaises(ValueError):
            encode_row("cid", {"a@0": [True]})


class TestEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.holdout = self.dir / "holdout.parquet"
        self.preds = self.dir / "predictions.csv"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, domains: list[str], gens: list[list[int]], cells: list[str]) -> subprocess.CompletedProcess[str]:
        _write_holdout(self.holdout, domains, gens)
        _write_csv(self.preds, cells)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}
        return subprocess.run(
            [sys.executable, str(EVALUATOR), str(self.holdout), str(self.preds)],
            capture_output=True,
            text=True,
            env=env,
        )

    def _small(self, cid: str, arm_counts: dict[tuple[str, int], int], length: int) -> tuple[list[str], list[str], list[list[int]]]:
        domains = ["general", "pt_fin"]
        gens = [[0] * length, [0, 0]]
        rows = _rows_for(cid, arm_counts, length)
        second = {key: [0, 0] for key in rows[0]}
        cells = [encode_row(cid, rows[0]), encode_row(cid, second)]
        return domains, cells, gens

    def test_paired_seed_value_and_n(self) -> None:
        cid = "rt-gr-kan-n1-vs-mlp-silu-n1"
        counts = {}
        for run, count in enumerate((5, 6, 7)):
            counts[("gr-kan-n1", run)] = count
        for run, count in enumerate((4, 5, 6)):
            counts[("mlp-silu-n1", run)] = count
        domains, cells, gens = self._small(cid, counts, 10)
        result = self._run(domains, gens, cells)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["n"], 2)
        self.assertAlmostEqual(payload["value"], 0.1, places=12)

    def test_fixed_parent_uses_ref_run_zero_only(self) -> None:
        cid = "q1-wsp-vs-rule"
        counts = {("kb-grid-wsp-sol", run): count for run, count in enumerate((5, 6, 7, 8, 9))}
        counts[("kb-grid-rule", 0)] = 4
        domains, cells, gens = self._small(cid, counts, 10)
        result = self._run(domains, gens, cells)
        self.assertEqual(result.returncode, 0, result.stderr)
        d = [0.1, 0.2, 0.3, 0.4, 0.5]
        mean = sum(d) / len(d)
        sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
        expected = mean - float(student_t.ppf(1.0 - 0.0125 / 2.0, len(d) - 1)) * sd / math.sqrt(len(d))
        self.assertAlmostEqual(json.loads(result.stdout)["value"], expected, places=12)

    def test_welch_value(self) -> None:
        cid = "q2-kb-wsp-vs-rand"
        counts = {("kb-edit-wsp-sol", run): count for run, count in enumerate((50, 55, 60, 65, 70))}
        counts.update({("kb-edit-rand", run): count for run, count in enumerate((40, 45, 50, 55, 60))})
        domains, cells, gens = self._small(cid, counts, 100)
        result = self._run(domains, gens, cells)
        self.assertEqual(result.returncode, 0, result.stderr)
        a = [0.50, 0.55, 0.60, 0.65, 0.70]
        b = [0.40, 0.45, 0.50, 0.55, 0.60]
        ma, mb = sum(a) / 5, sum(b) / 5
        va = sum((x - ma) ** 2 for x in a) / 4
        vb = sum((x - mb) ** 2 for x in b) / 4
        ta, tb = va / 5, vb / 5
        se = math.sqrt(ta + tb)
        df = (ta + tb) ** 2 / (ta * ta / 4 + tb * tb / 4)
        expected = (ma - mb) - float(student_t.ppf(1.0 - 0.0125 / 2.0, df)) * se
        self.assertAlmostEqual(json.loads(result.stdout)["value"], expected, places=12)

    def test_descriptive_value(self) -> None:
        cid = "b10-dscont-vs-dsfresh"
        counts = {("ds-cont", 0): 6, ("ds-fresh", 0): 4}
        domains, cells, gens = self._small(cid, counts, 10)
        result = self._run(domains, gens, cells)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertAlmostEqual(json.loads(result.stdout)["value"], 0.2, places=12)

    def test_cli_error_contract(self) -> None:
        cid = "q3-a"
        good = {f"q3-a-edit@{r}": [0, 0] for r in range(5)}
        good.update({f"q3-a-parent@{r}": [0, 0] for r in range(5)})
        bad_cells = encode_row(cid, dict(list(good.items())[:-1]))
        result = self._run(["general"], [[0, 0]], [bad_cells])
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.count("\n"), 1)
        self.assertNotIn("0 0", result.stderr)

    def test_error_cases(self) -> None:
        cid = "b10-grkan-vs-mlpsilu"
        base = {f"gr-kan-n1@{r}": [0, 0] for r in range(3)}
        base.update({f"mlp-silu-n1@{r}": [0, 0] for r in range(3)})

        def assert_error(domains, gens, cells):
            result = self._run(domains, gens, cells)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertEqual(result.stderr.count("\n"), 1)

        # Unknown contrast id.
        assert_error(["general"], [[0, 0]], [encode_row("not-registered", base)])

        # Missing required key.
        short = dict(base)
        short.pop("mlp-silu-n1@2")
        assert_error(["general"], [[0, 0]], [encode_row(cid, short)])

        # Length mismatch.
        mismatch = dict(base)
        mismatch["gr-kan-n1@0"] = [0]
        assert_error(["general"], [[0, 0]], [encode_row(cid, mismatch)])

        # Non-integer ids.
        assert_error(["general"], [[0, 0]], [f"{cid}|gr-kan-n1@0=x"])

        # Row count mismatch.
        assert_error(["general", "json"], [[0, 0], [0, 0]], [encode_row(cid, base)])

        # No general rows.
        assert_error(["pt_fin"], [[0, 0]], [encode_row(cid, base)])

        # Rows disagree on contrast id.
        assert_error(["general", "json"], [[0, 0], [0, 0]], [encode_row(cid, base), encode_row("q3-a", base)])

        # CSV with two columns.
        _write_holdout(self.holdout, ["general"], [[0, 0]])
        self.preds.write_text("a,b\n1,2\n", encoding="utf-8")
        with self.assertRaises(Exception):
            evaluator.evaluate(str(self.holdout), str(self.preds))


if __name__ == "__main__":
    unittest.main()
