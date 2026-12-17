"""Black-box acceptance tests for measure.draft_cache (synthetic resctrl trees)."""

import io
import json
import os
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] /
                       "experiments/stage-b-distillation/b5-cache-behavior/configs"))
import run_depth
from measure import draft_cache
from measure.resctrl import Resctrl

GROUP = "draftbench"


def build(root, *, cbm="ffff", features=("mbm_total_bytes", "llc_occupancy", "mbm_local_bytes"),
          root_schemata="MB:0=100\nL3:0=c000\n", group_ways=4, group_schemata=None,
          tasks="", mbm="1000", occ="2000", make_group=True, mon_files=True):
    root = pathlib.Path(root)
    l3 = root / "info" / "L3"
    l3.mkdir(parents=True)
    (l3 / "cbm_mask").write_text(cbm + "\n")
    (l3 / "min_cbm_bits").write_text("1\n")
    (l3 / "num_closids").write_text("16\n")
    if features is not None:
        mon = root / "info" / "L3_MON"
        mon.mkdir(parents=True)
        (mon / "mon_features").write_text("".join(f + "\n" for f in features))
    (root / "schemata").write_text(root_schemata)
    if make_group:
        g = root / GROUP
        g.mkdir()
        if group_schemata is None:
            group_schemata = f"L3:0={(1 << group_ways) - 1:x}\n"
        (g / "schemata").write_text(group_schemata)
        (g / "tasks").write_text(tasks)
        if mon_files:
            d = g / "mon_data" / "mon_L3_00"
            d.mkdir(parents=True)
            if mbm is not None:
                (d / "mbm_total_bytes").write_text(mbm + "\n")
            if occ is not None:
                (d / "llc_occupancy").write_text(occ + "\n")
    return Resctrl(root)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name

    def rc(self, **kw):
        return build(self.dir, **kw)


class CheckGroupTests(Base):
    def test_valid_ways_succeed(self):
        for ways in (1, 2, 4, 8, 14):
            with self.subTest(ways=ways):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, group_ways=ways)
                    self.assertIsNone(draft_cache.check_group(rc, ways))

    def test_extra_schemata_resources_ignored(self):
        rc = self.rc(root_schemata="MB:0=100\nL3:0=c000\nL2:0=ff\n",
                     group_schemata="MB:0=50\nL3:0=f\n")
        self.assertIsNone(draft_cache.check_group(rc, 4))

    def test_root_mask_overlapping_low_ways_rejected(self):
        rc = self.rc(root_schemata="L3:0=ffff\n")
        with self.assertRaises((ValueError, OSError)):
            draft_cache.check_group(rc, 4)  # overlaps low 14 ways

    def test_invalid_ways_values(self):
        rc = self.rc()
        for ways in (0, 3, 5, 16, -1, 15, 2.0, "4", None, True):
            with self.subTest(ways=ways):
                with self.assertRaises((ValueError, OSError, TypeError)):
                    draft_cache.check_group(rc, ways)

    def test_group_mask_wrong_for_ways(self):
        for sch in ("L3:0=7\n", "L3:0=1f\n", "L3:0=f0\n", "L3:0=0\n", "L3:0=ffff\n"):
            with self.subTest(sch=sch):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, group_schemata=sch)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.check_group(rc, 4)

    def test_root_mask_bad(self):
        for sch in ("L3:0=0\n", "L3:0=ffff\n", "L3:0=3fff\n", "L3:0=4000\nL3:0=8000\n",
                    "L3:0=c000;1=c000\n", "MB:0=100\n", "L3:0=zz\n", "L3:0=\n"):
            with self.subTest(sch=sch):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, root_schemata=sch)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.check_group(rc, 4)

    def test_group_schemata_ambiguous_or_missing(self):
        for sch in ("L3:0=f\nL3:0=f\n", "L3:0=f;1=f\n", "MB:0=100\n", "", "L3:1=f\n"):
            with self.subTest(sch=sch):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, group_schemata=sch)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.check_group(rc, 4)

    def test_occupied_group_rejected(self):
        for tasks in ("1234\n", "1\n2\n"):
            with self.subTest(tasks=tasks):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, tasks=tasks)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.check_group(rc, 4)

    def test_missing_group(self):
        rc = self.rc(make_group=False)
        with self.assertRaises((ValueError, OSError)):
            draft_cache.check_group(rc, 4)

    def test_missing_group_files(self):
        rc = self.rc()
        (pathlib.Path(self.dir) / GROUP / "tasks").unlink()
        with self.assertRaises((ValueError, OSError)):
            draft_cache.check_group(rc, 4)

    def test_wrong_cbm_mask(self):
        for cbm in ("fff", "7fff", "1ffff"):
            with self.subTest(cbm=cbm):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, cbm=cbm)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.check_group(rc, 4)

    def test_missing_monitor_features(self):
        for feats in (None, (), ("mbm_total_bytes",), ("llc_occupancy",),
                      ("mbm_local_bytes",)):
            with self.subTest(feats=feats):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, features=feats)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.check_group(rc, 4)

    def test_check_group_is_read_only(self):
        rc = self.rc()
        root = pathlib.Path(self.dir)

        def snap():
            return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
                    for p in sorted(root.rglob("*"))}
        before = snap()
        draft_cache.check_group(rc, 4)
        self.assertEqual(before, snap())


class SampleTests(Base):
    def test_sample_returns_ints(self):
        rc = self.rc(mbm="123456", occ="789")
        self.assertEqual(draft_cache.sample(rc), (123456, 789))

    def test_zero_permitted(self):
        rc = self.rc(mbm="0", occ="0")
        self.assertEqual(draft_cache.sample(rc), (0, 0))

    def test_unavailable_fails(self):
        for mbm, occ in (("Unavailable", "5"), ("5", "Unavailable"),
                         ("Unavailable", "Unavailable")):
            with self.subTest(mbm=mbm, occ=occ):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, mbm=mbm, occ=occ)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.sample(rc)

    def test_negative_fails(self):
        for mbm, occ in (("-1", "5"), ("5", "-1")):
            with self.subTest(mbm=mbm, occ=occ):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, mbm=mbm, occ=occ)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.sample(rc)

    def test_garbage_and_empty_fail(self):
        for mbm in ("abc", "", "1.5"):
            with self.subTest(mbm=mbm):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, mbm=mbm)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.sample(rc)

    def test_missing_counter_files_fail(self):
        for kw in ({"mbm": None}, {"occ": None}, {"mon_files": False}, {"make_group": False}):
            with self.subTest(kw=kw):
                with tempfile.TemporaryDirectory() as d:
                    rc = build(d, **kw)
                    with self.assertRaises((ValueError, OSError)):
                        draft_cache.sample(rc)


class TrafficPerTokenTests(unittest.TestCase):
    def test_basic(self):
        self.assertAlmostEqual(draft_cache.traffic_per_token(100, 1100, 10), 100.0)

    def test_fractional(self):
        self.assertAlmostEqual(draft_cache.traffic_per_token(0, 1, 4), 0.25)

    def test_zero_delta(self):
        self.assertEqual(draft_cache.traffic_per_token(500, 500, 7), 0.0)

    def test_returns_float(self):
        self.assertIsInstance(draft_cache.traffic_per_token(0, 10, 5), float)

    def test_backwards_delta(self):
        with self.assertRaises(ValueError):
            draft_cache.traffic_per_token(10, 9, 1)

    def test_negative_counters(self):
        for s, e in ((-1, 5), (0, -5), (-5, -1)):
            with self.subTest(s=s, e=e):
                with self.assertRaises(ValueError):
                    draft_cache.traffic_per_token(s, e, 1)

    def test_nonpositive_tokens(self):
        for t in (0, -1, -100):
            with self.subTest(t=t):
                with self.assertRaises(ValueError):
                    draft_cache.traffic_per_token(0, 10, t)


class ProbeTests(Base):
    def test_nested_allocations_with_balanced_model_order(self):
        names = ["m1", "m2", "m3"]
        jobs = list(run_depth.schedule(names))
        self.assertEqual(jobs, list(run_depth.schedule(names)))
        self.assertEqual([w for _, _, w in jobs], sorted(w for _, _, w in jobs))
        self.assertCountEqual(jobs, [(r, m, w) for w in (1, 2, 4, 8, 14)
                                     for r in range(5) for m in names])
        self.assertGreater(len({tuple(jobs[i+j][1] for j in range(3)) for i in range(0, len(jobs), 3)}), 1)

    def test_priming_reaps_helper_before_measurement(self):
        rc = self.rc()
        with patch.object(run_depth.sp, "Popen") as popen, patch.object(run_depth.time, "sleep"), \
                patch.object(run_depth, "sample", side_effect=[ValueError("Unavailable"), (100, 200)]):
            helper = popen.return_value.__enter__.return_value
            helper.poll.return_value = None
            run_depth.prime_counters(rc)
            helper.kill.assert_called_once()
            helper.wait.assert_called_once()

    def test_priming_fails_on_corrupt_counter(self):
        with patch.object(run_depth.sp, "Popen") as popen, patch.object(run_depth.time, "sleep"):
            helper = popen.return_value.__enter__.return_value
            helper.poll.return_value = None
            with self.assertRaises(ValueError):
                run_depth.prime_counters(self.rc(mbm="corrupt"))
            helper.wait.assert_called_once()

    def test_two_separate_counter_windows(self):
        tasks = "\n".join(t.name for t in pathlib.Path("/proc/self/task").iterdir())
        rc = self.rc(tasks=tasks)
        events = ["prefill", {"prefill_us": 30}, {"decode_us": 44, "predicted": [5, 8, 3]}]
        proc = SimpleNamespace(pid=os.getpid(), stdin=io.StringIO(),
                               stdout=io.StringIO("\n".join(map(json.dumps, events))))
        trace = dict(id="toy", domain="test", prompt_n=4, tokens=[5, 7, 3])
        swaps = [{"pswpin": 0, "pswpout": n} for n in (3, 5)]
        with patch.object(run_depth, "sample", side_effect=[(100, 4), (180, 8), (240, 10)]), \
                patch.object(run_depth, "swap", side_effect=swaps):
            result = run_depth.measure(proc, rc, trace)
        self.assertEqual([result["swap_start"], result["swap_end"]], swaps)
        self.assertEqual(result["prefill_mbm_B_per_token"], 20)
        self.assertEqual(result["decode_mbm_B_per_token"], 30)
        self.assertEqual(result["decode_end_llc_bytes"], 10)
        self.assertEqual(result["decode_us_per_token"], 22)
        self.assertEqual(result["top1_matches"], 2)
        self.assertEqual(proc.stdin.getvalue().splitlines()[1:], ["go", "go"])

    def test_unmonitored_host_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "resctrl"):
            run_depth.check_host(self.rc())

    def test_width_has_same_format_and_same_width_controls(self):
        times = {"L12-Q8_0": 10, "L12-Q4_K_M": 8, "W2560-Q8_0": 15, "W2560-Q4_K_M": 12}
        rows = [dict(model=m, ways=14, id="toy", domain="test", state="warm",
                     repeat=i, decode_us_per_token=t, decode_mbm_B_per_token=3,
                     decode_end_llc_bytes=8, top1_matches=2, positions=3)
                for m, t in times.items() for i in range(5)]
        cells = {r["model"]: r for r in run_depth.summarize(rows)}
        wide = cells["W2560-Q4_K_M"]
        self.assertEqual(wide["latency_ratio_vs_W2560-Q8_0"], (0.8, 0.8, 0.8))
        self.assertEqual(wide["latency_ratio_vs_L12-Q4_K_M"], (1.5, 1.5, 1.5))

    def test_paired_summary_excludes_first_and_rejects_missing_repeats(self):
        rows = [dict(model=name, ways=14, id="toy", domain="test", state="warm",
                     repeat=i, decode_us_per_token=time, decode_mbm_B_per_token=3,
                     decode_end_llc_bytes=8, top1_matches=2, positions=3)
                for name, time in (("L12-Q8_0", 6), ("L18-Q8_0", 9)) for i in range(5)]
        first = dict(rows[0], state="first", decode_us_per_token=200)
        self.assertEqual(run_depth.summarize([first] + rows)[1]["latency_ratio_vs_L12-Q8_0"], (1.5, 1.5, 1.5))
        with self.assertRaisesRegex(ValueError, "unpaired"):
            run_depth.summarize(rows[:-1])


if __name__ == "__main__":
    unittest.main()
