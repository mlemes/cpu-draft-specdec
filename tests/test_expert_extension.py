"""Black-box tests for src/train/expert_extension.py (paired_order)."""

from __future__ import annotations

import copy
import random
import unittest

from train import expert_extension as ee


def prompts():
    return [
        {"id": "p1", "text": "alpha", "meta": {"k": [1, 2]}},
        {"id": "p2", "text": "beta", "meta": {"k": [3]}},
        {"id": "p3", "text": "gamma", "meta": None},
    ]


def reference(order=("p2", "p3", "p1")):
    rows = [{"id": order[0], "state": "first", "x": 1}]
    rows += [{"id": i, "state": "warm", "x": n} for n, i in enumerate(order)]
    return rows


def expected_counts(repeat):
    c = [12, 18, 24]
    random.Random(1234 + repeat).shuffle(c)
    return c


class PairedOrderTests(unittest.TestCase):
    def test_items_follow_warm_reference_order(self):
        items, _ = ee.paired_order(prompts(), reference(), repeat=0)
        self.assertEqual([r["id"] for r in items], ["p2", "p3", "p1"])

    def test_returns_original_prompt_dicts(self):
        rows = prompts()
        items, _ = ee.paired_order(rows, reference(), repeat=0)
        by_id = {r["id"]: r for r in rows}
        for it in items:
            self.assertIs(it, by_id[it["id"]])
            self.assertNotIn("state", it)

    def test_counts_deterministic_shuffle_for_each_repeat(self):
        for repeat in range(5):
            _, counts = ee.paired_order(prompts(), reference(), repeat=repeat)
            self.assertEqual(list(counts), expected_counts(repeat))

    def test_counts_are_permutation(self):
        _, counts = ee.paired_order(prompts(), reference(), repeat=2)
        self.assertEqual(sorted(counts), [12, 18, 24])

    def test_repeatable_calls(self):
        a = ee.paired_order(prompts(), reference(), repeat=3)
        b = ee.paired_order(prompts(), reference(), repeat=3)
        self.assertEqual(a, b)

    def test_does_not_mutate_inputs(self):
        rows, ref = prompts(), reference()
        rows0, ref0 = copy.deepcopy(rows), copy.deepcopy(ref)
        ee.paired_order(rows, ref, repeat=1)
        self.assertEqual(rows, rows0)
        self.assertEqual(ref, ref0)

    def test_input_row_order_irrelevant(self):
        rows = list(reversed(prompts()))
        items, _ = ee.paired_order(rows, reference(), repeat=0)
        self.assertEqual([r["id"] for r in items], ["p2", "p3", "p1"])

    def test_first_id_equal_to_first_warm_accepted(self):
        items, _ = ee.paired_order(prompts(), reference(("p3", "p1", "p2")), repeat=4)
        self.assertEqual([r["id"] for r in items], ["p3", "p1", "p2"])

    def test_invalid_repeats(self):
        for bad in (-1, 5, 100, True, False, 1.0, "1", None):
            with self.subTest(repeat=bad):
                with self.assertRaises(ValueError):
                    ee.paired_order(prompts(), reference(), repeat=bad)

    def test_repeat_is_keyword_only(self):
        with self.assertRaises(TypeError):
            ee.paired_order(prompts(), reference(), 0)

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            ee.paired_order([], reference(), repeat=0)
        with self.assertRaises(ValueError):
            ee.paired_order(prompts(), [], repeat=0)

    def test_malformed_rows(self):
        bad_prompts = [
            [{"id": "p1"}, {"id": "p2"}, {"text": "no id"}],
            [{"id": "p1"}, {"id": "p2"}, {"id": 3}],
            [{"id": "p1"}, {"id": "p2"}, "p3"],
        ]
        for rows in bad_prompts:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    ee.paired_order(rows, reference(), repeat=0)
        for mut in (
            lambda r: r[1].pop("id"),
            lambda r: r[2].pop("state"),
            lambda r: r[2].update(id=7),
            lambda r: r.__setitem__(3, "p1"),
        ):
            ref = reference()
            mut(ref)
            with self.subTest(mut=mut):
                with self.assertRaises(ValueError):
                    ee.paired_order(prompts(), ref, repeat=0)

    def test_duplicate_prompt_ids(self):
        rows = prompts()
        rows[2]["id"] = "p1"
        with self.assertRaises(ValueError):
            ee.paired_order(rows, reference(), repeat=0)

    def test_duplicate_reference_warm_ids(self):
        ref = reference()
        ref[3]["id"] = "p3"
        with self.assertRaises(ValueError):
            ee.paired_order(prompts(), ref, repeat=0)

    def test_missing_id_in_reference(self):
        ref = reference()[:-1]
        with self.assertRaises(ValueError):
            ee.paired_order(prompts(), ref, repeat=0)

    def test_extra_id_in_reference(self):
        ref = reference() + [{"id": "p9", "state": "warm"}]
        with self.assertRaises(ValueError):
            ee.paired_order(prompts(), ref, repeat=0)

    def test_extra_prompt_not_in_reference(self):
        rows = prompts() + [{"id": "p9"}]
        with self.assertRaises(ValueError):
            ee.paired_order(rows, reference(), repeat=0)

    def test_bad_states(self):
        for state in ("cold", "", None, "FIRST"):
            ref = reference()
            ref[2]["state"] = state
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    ee.paired_order(prompts(), ref, repeat=0)

    def test_first_state_must_be_first_row_and_unique(self):
        ref = reference()
        ref[0]["state"] = "warm"
        with self.assertRaises(ValueError):
            ee.paired_order(prompts(), ref, repeat=0)
        ref = reference()
        ref[2]["state"] = "first"
        with self.assertRaises(ValueError):
            ee.paired_order(prompts(), ref, repeat=0)
        ref = reference()[1:]  # no first row
        with self.assertRaises(ValueError):
            ee.paired_order(prompts(), ref, repeat=0)

    def test_first_id_must_match_first_warm_id(self):
        ref = reference()
        ref[0]["id"] = "p1"  # first warm is p2
        with self.assertRaises(ValueError):
            ee.paired_order(prompts(), ref, repeat=0)


if __name__ == "__main__":
    unittest.main()
