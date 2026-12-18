import copy
import unittest

from measure.block_lengths import plan, summarize_counters

GAMMAS = {"target": 0, "g2": 2, "g4": 4, "g6": 6}


def _rows(n=8):
    return [{"id": f"p{i}", "prompt": f"text {i}"} for i in range(n)]


def _req(before, after, ntok):
    return {
        "before": {"mbm_llc": before},
        "after": {"mbm_llc": after},
        "tokens": list(range(ntok)),
    }


class PlanTest(unittest.TestCase):
    def test_structure_and_gammas(self):
        out = list(plan(_rows()))
        self.assertEqual(len(out), 5 * 4)
        self.assertEqual({r for r, _, _, _ in out}, set(range(5)))
        for r, arm, gamma, items in out:
            self.assertIn(arm, GAMMAS)
            self.assertEqual(gamma, GAMMAS[arm])
        for r in range(5):
            arms = [a for rr, a, _, _ in out if rr == r]
            self.assertEqual(sorted(arms), sorted(GAMMAS))

    def test_items_cover_all_rows(self):
        rows = _rows()
        for _, _, _, items in plan(rows):
            self.assertEqual(sorted(map(repr, items)), sorted(map(repr, rows)))

    def test_prompt_order_identical_within_repeat(self):
        by_repeat = {}
        for r, _, _, items in plan(_rows(12)):
            by_repeat.setdefault(r, []).append([x["id"] for x in items])
        for orders in by_repeat.values():
            self.assertTrue(all(o == orders[0] for o in orders))

    def test_deterministic_for_seed(self):
        a = [(r, arm, g, [x["id"] for x in it]) for r, arm, g, it in plan(_rows(), seed=7)]
        b = [(r, arm, g, [x["id"] for x in it]) for r, arm, g, it in plan(_rows(), seed=7)]
        self.assertEqual(a, b)

    def test_default_seed_is_1234(self):
        a = [(r, arm, [x["id"] for x in it]) for r, arm, _, it in plan(_rows())]
        b = [(r, arm, [x["id"] for x in it]) for r, arm, _, it in plan(_rows(), seed=1234)]
        self.assertEqual(a, b)

    def test_shuffled_and_varies(self):
        rows = _rows(12)
        orders = set()
        for r, _, _, items in plan(rows):
            orders.add(tuple(x["id"] for x in items))
        self.assertGreater(len(orders), 1)
        seqs = {}
        for r, arm, _, _ in plan(rows):
            seqs.setdefault(r, []).append(arm)
        arm_orders = {tuple(v) for v in seqs.values()}
        self.assertGreater(len(arm_orders), 1)

    def test_different_seeds_differ(self):
        def sig(seed):
            return [(r, arm, tuple(x["id"] for x in it)) for r, arm, _, it in plan(_rows(12), seed=seed)]
        self.assertNotEqual(sig(1), sig(2))

    def test_no_input_mutation(self):
        rows = _rows()
        snap = copy.deepcopy(rows)
        list(plan(rows))
        self.assertEqual(rows, snap)


class SummarizeTest(unittest.TestCase):
    def test_basic(self):
        rows = [
            _req([100, 10], [300, 50], 4),   # delta 200
            _req([0, 0], [100, 150], 6),     # delta 100
        ]
        s = summarize_counters(rows)
        self.assertEqual(s["valid_requests"], 2)
        self.assertEqual(s["missing_requests"], 0)
        self.assertAlmostEqual(s["mbm_bytes_per_token"], 300 / 10)
        self.assertAlmostEqual(s["mean_end_llc_bytes"], 100)

    def test_unavailable_boundary_excluded(self):
        rows = [
            _req([0, 0], [100, 20], 5),
            _req(None, [100, 40], 5),
            _req([0, 0], None, 5),
        ]
        s = summarize_counters(rows)
        self.assertEqual(s["valid_requests"], 1)
        self.assertEqual(s["missing_requests"], 2)
        self.assertAlmostEqual(s["mbm_bytes_per_token"], 20)
        self.assertAlmostEqual(s["mean_end_llc_bytes"], 20)

    def test_negative_delta_excluded(self):
        rows = [_req([0, 0], [100, 10], 10), _req([500, 0], [100, 90], 10)]
        s = summarize_counters(rows)
        self.assertEqual(s["valid_requests"], 1)
        self.assertEqual(s["missing_requests"], 1)
        self.assertAlmostEqual(s["mbm_bytes_per_token"], 10)
        self.assertAlmostEqual(s["mean_end_llc_bytes"], 10)

    def test_zero_tokens_excluded(self):
        rows = [_req([0, 0], [100, 10], 10), _req([0, 0], [999, 999], 0)]
        s = summarize_counters(rows)
        self.assertEqual(s["valid_requests"], 1)
        self.assertEqual(s["missing_requests"], 1)
        self.assertAlmostEqual(s["mbm_bytes_per_token"], 10)
        self.assertAlmostEqual(s["mean_end_llc_bytes"], 10)

    def test_occupancy_can_decrease(self):
        s = summarize_counters([_req([5, 20], [8, 7], 3)])
        self.assertEqual(s["valid_requests"], 1)
        self.assertEqual(s["mean_end_llc_bytes"], 7)

    def test_zero_delta_is_valid(self):
        s = summarize_counters([_req([5, 1], [5, 7], 3)])
        self.assertEqual(s["valid_requests"], 1)
        self.assertEqual(s["mbm_bytes_per_token"], 0)

    def test_pooled_not_mean_of_ratios(self):
        rows = [_req([0, 0], [100, 0], 1), _req([0, 0], [100, 0], 9)]
        s = summarize_counters(rows)
        self.assertAlmostEqual(s["mbm_bytes_per_token"], 20)

    def test_empty_and_all_invalid(self):
        for rows in ([], [_req(None, None, 3), _req([0, 0], [1, 1], 0)]):
            s = summarize_counters(rows)
            self.assertEqual(s["valid_requests"], 0)
            self.assertEqual(s["missing_requests"], len(rows))
            self.assertIsNone(s["mbm_bytes_per_token"])
            self.assertIsNone(s["mean_end_llc_bytes"])


if __name__ == "__main__":
    unittest.main()
