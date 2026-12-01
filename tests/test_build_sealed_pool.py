"""Unit tests for the pure helpers in src/data/build_sealed_pool.py (no pyarrow needed)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "data"))

from build_sealed_pool import (  # noqa: E402
    JSON_SOURCE,
    dedupe_rows,
    free_windows,
    json_prompt_rows,
    locate_spans,
    norm,
)


class TestNorm(unittest.TestCase):
    def test_collapses_and_strips(self):
        self.assertEqual(norm("  a \n\t b  "), "a b")
        self.assertEqual(norm(""), "")
        self.assertEqual(norm("a\n\nb"), "a b")


class TestLocateSpans(unittest.TestCase):
    def test_single_and_multiple(self):
        words = ["a", "b", "c", "a", "b", "c"]
        self.assertEqual(locate_spans(words, ["b", "c"]), [(1, 3), (4, 6)])
        self.assertEqual(locate_spans(words, ["a", "b", "c"]), [(0, 3), (3, 6)])

    def test_no_match_and_empty_prompt(self):
        self.assertEqual(locate_spans(["a", "b"], ["b", "a"]), [])
        self.assertEqual(locate_spans(["a", "b"], []), [])
        self.assertEqual(locate_spans([], ["a"]), [])
        self.assertEqual(locate_spans(["a"], ["a"]), [(0, 1)])

    def test_overlapping_matches(self):
        self.assertEqual(locate_spans(["a", "a", "a"], ["a", "a"]), [(0, 2), (1, 3)])


class TestFreeWindows(unittest.TestCase):
    def test_exact_walk_and_dropped_remainder(self):
        words = list("x" * 350)
        self.assertEqual(free_windows(words, [], random.Random(0), 100, 100),
                         [(0, 100), (100, 200), (200, 300)])

    def test_used_splits_runs(self):
        words = list("x" * 350)
        self.assertEqual(free_windows(words, [(50, 60)], random.Random(0), 100, 100),
                         [(60, 160), (160, 260)])

    def test_run_shorter_than_k_min_is_dropped(self):
        words = list("x" * 200)
        self.assertEqual(free_windows(words, [], random.Random(0), 130, 130), [(0, 130)])
        self.assertEqual(free_windows(words, [(0, 100)], random.Random(0), 130, 130), [])

    def test_remainder_at_least_k_min_is_used(self):
        # run (0, 140) with k_min = k_max = 130: one 130-word window, 10-word remainder dropped
        self.assertEqual(free_windows(list("x" * 140), [], random.Random(0), 130, 130), [(0, 130)])
        # run (0, 260) with k_min = k_max = 130: exactly two windows, no remainder
        self.assertEqual(free_windows(list("x" * 260), [], random.Random(0), 130, 130),
                         [(0, 130), (130, 260)])

    def test_invariants_and_determinism(self):
        words = [f"w{i % 50}" for i in range(2000)]
        used = [(100, 400), (900, 950), (1990, 2100)]  # last one overruns the end
        a = free_windows(words, used, random.Random(7), 120, 260)
        b = free_windows(words, used, random.Random(7), 120, 260)
        self.assertEqual(a, b)
        self.assertEqual(a, sorted(a))
        blocked = set(range(100, 400)) | set(range(900, 950))
        for s, e in a:
            self.assertGreaterEqual(e - s, 120)
            self.assertLessEqual(e - s, 260)
            self.assertGreaterEqual(s, 0)
            self.assertLessEqual(e, len(words))
            self.assertFalse(blocked & set(range(s, e)))
        self.assertTrue(all(a[i][1] <= a[i + 1][0] for i in range(len(a) - 1)))

    def test_empty_words(self):
        self.assertEqual(free_windows([], [], random.Random(0)), [])


class TestDedupeRows(unittest.TestCase):
    def test_banned_and_duplicates(self):
        rows = [{"t": " a  b "}, {"t": "c"}, {"t": "a b"}, {"t": "banned"}, {"t": "c "}]
        out = dedupe_rows(rows, {"banned"}, lambda r: r["t"])
        self.assertEqual(out, [{"t": " a  b "}, {"t": "c"}])

    def test_string_key(self):
        rows = [{"t": "x"}, {"t": "x "}]
        self.assertEqual(dedupe_rows(rows, set(), "t"), [{"t": "x"}])


def _row(system, human, answer="{}"):
    return {"conversations": [{"from": "system", "value": system},
                              {"from": "human", "value": human},
                              {"from": "gpt", "value": answer}]}


class TestJsonPromptRows(unittest.TestCase):
    def test_filters_banned_and_duplicates(self):
        rows = [
            _row("s1", "one"),
            _row("s2", "two"),
            _row("s3", "two "),          # duplicate of "two" after normalisation
            _row("s4", "banned"),        # banned user
            {"conversations": [{"from": "human", "value": "no system"}]},
            {"conversations": [{"from": "system", "value": "s"}]},
            {},
        ]
        out = json_prompt_rows(rows, {norm("banned")}, 2, random.Random(0))
        self.assertEqual(len(out), 2)
        self.assertEqual([r["id"] for r in out], ["json-000", "json-001"])
        self.assertTrue(all(r["domain"] == "json" and r["source"] == JSON_SOURCE for r in out))
        humans = {r["prompt"].split("<|im_start|>user\n")[1].split("<|im_end|>")[0] for r in out}
        self.assertEqual(humans, {"one", "two"})

    def test_seeded_sample_order(self):
        rows = [_row("s", f"u{i}") for i in range(10)]
        a = json_prompt_rows(rows, set(), 4, random.Random(3))
        b = json_prompt_rows(rows, set(), 4, random.Random(3))
        self.assertEqual(a, b)
        self.assertEqual(len({r["prompt"] for r in a}), 4)

    def test_too_few_raises(self):
        rows = [_row("s", "u0"), _row("s", "u1")]
        with self.assertRaises(ValueError):
            json_prompt_rows(rows, set(), 3, random.Random(0))


if __name__ == "__main__":
    unittest.main()
